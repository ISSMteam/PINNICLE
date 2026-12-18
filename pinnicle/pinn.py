import os
import glob
import re
import deepxde as dde
import numpy as np
import warnings

from pathlib import Path
from .utils import save_dict_to_json, load_dict_from_json, History, plot_solutions, data_misfit
from .nn import FNN
from .physics import Physics
from .domain import Domain
from .parameter import Parameters
from .modeldata import Data
from .pointsetbc import *


class PINN:
    """ a basic PINN model
    """
    def __init__(self, params={}, loadFrom=None):
        # load setup parameters
        if loadFrom is not None:
            if os.path.exists(loadFrom):
                # overwrite params with saved params.json file
                params = self.load_setting(path=loadFrom)
            else:
                raise ValueError(f"File {loadFrom} is not found, please double check the settings!")

        self.params = Parameters(params)

        # initialize random seed
        print('Configuring random seed: '+str(self.params.training.random_seed))
        dde.config.set_random_seed(self.params.training.random_seed)

        # set up the model according to self.params
        self.setup() 

    def apply_transfer_learning(self, cfg=None):
        """load pretrained weights + freeze parameters based on cfg

        cfg can be:
        -dict (from params.param_dict["transfer_learning"])
        -object with attributes (enabled, weights_path, freeze,etc)
        """
        from .utils.transfer_learning import apply_transfer_learning as _apply

        if cfg is None:
            #use parameter parsing logic from the model instead of PyTorch
            cfg = getattr(self.params, "param_dict", {}).get("transfer_learning", None)

        return _apply(self, cfg)

    def check_path(self, path, loadOnly=False):
        """check the path, set to default, and create folder if needed
        """
        if path == "":
            path = self.params.training.save_path
        # recursively create paths
        if not loadOnly:
            os.makedirs(path, exist_ok=True)
        return path

    def compile(self, opt=None, epochs=None, loss=None, lr=None, loss_weights=None, decay=None):
        """ compile the model, the main purpose is to check if the current setting works for the training 
        """

        if opt is None:
            opt = self.params.training.optimizers[0]

        if epochs is None:
            epochs = self.params.training.epochs[0]

        # if start with L-BFGS
        if opt == "L-BFGS":
            dde.optimizers.config.set_LBFGS_options(maxiter=epochs)

        if loss is None:
            loss = self.params.training.loss_functions

        if lr is None:
            lr = self.params.training.learning_rate

        if (decay is None) and (self.params.training.decay_steps > 0) and (self.params.training.decay_rate>0.0):
            decay = ("inverse time", self.params.training.decay_steps, self.params.training.decay_rate)

        if loss_weights is None:
            loss_weights = self.params.training.loss_weights

        # compile the model
        self.model.compile(opt, loss=loss, lr=lr, decay=decay, loss_weights=loss_weights)

    def find_closest_model_file(self, path, subfolder="pinn", name="model", epochs=0, fileformat=""):
        """
        Find files in {path}/{subfolder}/ with filename format:
    
            {name}-{integer_epoch}.{extension}
    
        Then return the file with the largest integer_epoch <= epochs.
        
        If file not found, will chose a backup model such that the difference
        in epochs is a tenth of the number of training epochs
        """
    
        model_dir = Path(path) / subfolder
    
        if not model_dir.exists():
            raise FileNotFoundError(f"Model directory does not exist: {model_dir}")
    
        # Match filenames like model-1000.keras, model-2000.h5, etc.
        if fileformat:
            fileformat = fileformat.lstrip(".")
            regex = re.compile(rf"^{re.escape(name)}-(\d+)\.{re.escape(fileformat)}$")
        else:
            regex = re.compile(rf"^{re.escape(name)}-(\d+)\.(.+)$")
    
        candidates = []
        epochdiff = np.inf

        for file in model_dir.glob(f"{name}-*.*"):
            match = regex.match(file.name)
            if match is None:
                continue
    
            file_epochs = int(match.group(1))
    
            if file_epochs <= epochs:
                candidates.append((file_epochs, file))

            if abs(file_epochs-epochs) < epochdiff:
                backup_candidate = (file_epochs, file)
                epochdiff = abs(file_epochs - epochs)
    
        if not candidates:
            if epochdiff < epochs//10:
                candidates.append(backup_candidate)
            else:
                raise FileNotFoundError(
                    f"No model file found in {model_dir} with format "
                    f"{name}-<epochs>.<extension> and epochs <= {epochs}"
                )

        # Pick the largest epoch that is <= epochs
        best_epochs, best_file = max(candidates, key=lambda x: x[0])
    
        return str(best_file)

    def load_model(self, path="", epochs=-1, subfolder="pinn", name="model", fileformat=""):
        """load the neural network from saved model
        """
        # take the final epochs
        if epochs == -1:
            epochs = sum(self.params.training.epochs)

        # get the path
        path = self.check_path(path, loadOnly=True)

        filename = self.find_closest_model_file(
            path=path,
            subfolder=subfolder,
            name=name,
            epochs=epochs,
            fileformat=fileformat,
        )

        # TODO: improve this step
        # need to predict once, otherwise the weights can not be restored to the nn
        # use the last optimizer to compile
        self.compile(opt=self.params.training.optimizers[-1])
        self.model.predict(np.zeros([1, len(self.params.nn.input_variables)]))

        # now the weights can be loaded
        if dde.backend.backend_name == "pytorch":
            self.model.restore(filename, device=dde.backend.torch.get_default_device())
        else:
            self.model.restore(filename)
        
        # compile again just to prepare for later use
        self.compile(opt=self.params.training.optimizers[-1])

    def load_setting(self, path="", filename="params.json"):
        """ load the settings from file
        """
        path = self.check_path(path, loadOnly=True)
        return load_dict_from_json(path, filename)

    def plot_history(self, path=""):
        """ plot training history
        """
        path = self.check_path(path)
        self.history.plot(path)

    def plot_predictions(self, path="", filename="2Dsolution.png", **kwargs):
        """ plot model predictions

        Args:
            path (Path, str): Path to save the figures
            filename (str): name to save the figures, if set to None, then the figure will not be saved
            X_ref (dict): Coordinates of the reference solutions, if None, then just plot the predicted solutions
            u_ref (dict): Reference solutions, if None, then just plot the predicted solutions
            cols (int): Number of columns of subplot
        """
        path = self.check_path(path)
        plot_solutions(self, path=path, filename=filename, **kwargs)

    def save_history(self, path=""):
        """ save training history
        """
        path = self.check_path(path)
        self.history.save(path)

    def save_model(self, path="", subfolder="pinn", name="model"):
        """save the neural network to the hard disk
        """
        path = self.check_path(path)
        self.model.save(f"{path}/{subfolder}/{name}")

    def save_setting(self, path="", subfolder="pinn"):
        """ save settings from self.params.param_dict
        """
        path = self.check_path(path)
        save_dict_to_json(self.params.param_dict, path, "params.json")
        # create path/pinn/ to save the model weights
        self.check_path(f"{path}/{subfolder}/")
    
    def setup(self):
        """ setup the model according to `self.params` from the constructor
        """
        # Step 2: set physics, all the rest steps depend on what pdes are included in the model
        self.physics = Physics(self.params.physics)
        # assign default physic.input_var, output_var, outout_lb, and output_ub to nn
        self._update_nn_parameters()

        # Step 3: load all avaliable data on the given domain and set up for training data
        # domain of the model
        self.domain = Domain(self.params.domain)
        # create an instance of Data
        self.model_data = Data(self.params.data)
        # load from data file
        self.model_data.load_data(self.domain, self.physics)
        # update according to the setup: input_variables defined by the physics
        self.model_data.prepare_training_data(transient=self.params.domain.time_dependent, default_time=self.params.domain.start_time)

        # Step 4: update training data
        self.training_data, self.loss_names, self.params.training.loss_weights, self.params.training.loss_functions = self.update_training_data(self.model_data)

        # Step 5: set up deepxde training data object using PDE + data
        #  deepxde data object
        self.dde_data = dde.data.PDE(
                self.domain.geometry,
                self.physics.pdes,
                self.training_data,  # all the data loss will be evaluated
                num_domain=self.params.domain.num_collocation_points, # collocation points
                num_boundary=0,  # no need to set for data misfit, unless add calving front boundary, etc.
                num_test=None)

        # Step 6: set up neural networks
        # automate the input scaling according to the domain, this step need to be done before setting up NN
        self._update_ub_lb_in_nn(self.model_data)
        # define the neural network in use
        self.nn = FNN(self.params.nn)
        # save B if it is not defined by the user and generated by FFT
        if (self.params.nn.fft):
            if (self.params.nn.B is None): 
                self.params.param_dict.update({"B": dde.backend.to_numpy(self.nn.B).tolist()})
                # Save time B if time-dependent FFT
                if (self.params.nn.time_dependent):
                    self.params.param_dict.update({"time_B": dde.backend.to_numpy(self.nn.time_B).tolist()})

        # Step 7: setup the deepxde PINN model
        self.model = dde.Model(self.dde_data, self.nn.net)

        # Run transfer learning automatically if enabled
        tl_cfg = None
        if hasattr(self, "params") and hasattr(self.params, "param_dict"):
            tl_cfg = self.params.param_dict.get("transfer_learning", None)

        if isinstance(tl_cfg, dict) and tl_cfg.get("enabled", False):
            # Only auto run if the method exists 
            if hasattr(self, "apply_transfer_learning") and callable(getattr(self, "apply_transfer_learning")):
                # Only attempt the torch "materialize params" if torch is available
                try:
                    import torch
                    in_dim = len(self.params.nn.input_variables)
                    _ = self.model.net(torch.zeros((1, in_dim), dtype=torch.float32))
                except Exception:
                    pass

                self.apply_transfer_learning(tl_cfg)
            
    def train(self, iterations=0):
        """ train the model
        """
        # save settings before training
        if self.params.training.is_save:
            self.save_setting()

        # get callback function list
        callbacks = self.update_callbacks()

        # start training
        if iterations == 0:
            iterations = self.params.training.epochs

        # make the input iteration to be a list
        if isinstance(iterations, int):
            iterations = [iterations]

        for it, opt in zip(iterations, self.params.training.optimizers):
            self.compile(opt=opt, epochs=it)
            self._loss_history, self._train_state = self.model.train(iterations=it, 
                                                                     display_every=1, 
                                                                     disregard_previous_best=True, 
                                                                     callbacks=callbacks)
        # prepare history
        self.history = History(self._loss_history, self.loss_names)

        # save history and model variables after training
        if self.params.training.is_save: 
            self.save_history()
            self.save_model()

        # plot history and best results
        if self.params.training.is_plot: 
            self.plot_history()

    def update_callbacks(self, params=None):
        """ update callback functions for the training according to the settings in params
        """
        if params is None:
            params = self.params.training

        # add callbacks
        if params.has_callbacks:
            callbacks = []
            # early stop
            if params.has_EarlyStopping():
                callbacks.append(dde.callbacks.EarlyStopping(min_delta=params.min_delta, patience=params.patience))
            # check points will be saved to
            if params.has_ModelCheckpoint():
                path = self.check_path("")
                subfolder = "pinn"
                name = "model"
                cpPath = f"{path}/{subfolder}/{name}"
                callbacks.append(dde.callbacks.ModelCheckpoint(cpPath, save_better_only=True))
            # resampler of the collocation points
            if params.has_PDEPointResampler():
                callbacks.append(dde.callbacks.PDEPointResampler(period=params.period))
            # mini-batch for data points
            if params.has_MiniBatch():
                callbacks.append(dde.callbacks.PDEPointResampler(period=1, pde_points=False, bc_points=True))
            return callbacks
        else:
            return None

    def update_training_data(self, training_data):
        """ update data set used for the training, the order follows 'output_variables'
        """
        def min_or_none(a, b):
            if a is None or b is None:
                return None
            return min(a, b)
        # loop through all the PDEs, find those avaliable in the training data, add to the PointSetBC
        training_temp = [dde.icbc.PointSetBC(training_data.X[d], training_data.sol[d], component=i, 
            batch_size=min_or_none(self.params.training.mini_batch, training_data.sol[d].shape[0]), shuffle=True)
                  for i,d in enumerate(self.params.nn.output_variables) if d in training_data.sol]

        # the names of the loss: the order of data follows 'output_variables'
        loss_names = self.physics.residuals + [d for d in self.physics.output_var if d in self.model_data.sol]
        # update the weights for training in the same order
        loss_weights = self.physics.pde_weights + [self.physics.data_weights[i] for i,d in enumerate(self.physics.output_var) if d in self.model_data.sol]
    
        # update loss functions to a list, if not
        if not isinstance(self.params.training.loss_functions, list):
            loss_functions = [self.params.training.loss_functions]*len(loss_weights)
        else:
            # copy the list: it is the same object as param_dict["loss_functions"], which is saved to
            # params.json, so appending additional losses or replacing raw-output losses with
            # callables below must not modify it
            loss_functions = list(self.params.training.loss_functions)

        # if additional_loss is not empty
        if self.params.training.additional_loss:
            for d in self.params.training.additional_loss:
                if (d in training_data.X):
                    # append to training_temp for those in the physics
                    if d in self.params.nn.output_variables:
                        # get the index in output of nn
                        i = self.params.nn.output_variables.index(d)
                        # training data
                        training_temp.append(dde.icbc.PointSetBC(training_data.X[d], training_data.sol[d], component=i))
                    # if the variable is not part of the output from nn
                    # currently, only implement 'vel'
                    elif d == "vel":
                        training_temp.append(dde.icbc.PointSetOperatorBC(training_data.X[d], training_data.sol[d], self.physics.vel_mag,
                                                                         batch_size=min_or_none(self.params.training.mini_batch, training_data.sol[d].shape[0]), shuffle=True))
                    elif d == "vel_MC":
                        training_temp.append(dde.icbc.PointSetOperatorBC(training_data.X[d], training_data.sol[d], self.physics.vel_mag_MC,
                                                                         batch_size=min_or_none(self.params.training.mini_batch, training_data.sol[d].shape[0]), shuffle=True))
                    elif d == "dH_MC":
                        training_temp.append(dde.icbc.PointSetOperatorBC(training_data.X[d], training_data.sol[d], self.physics.dH_MC,
                                                                         batch_size=min_or_none(self.params.training.mini_batch, training_data.sol[d].shape[0]), shuffle=True))
                    elif d == "smb_MC":
                        training_temp.append(dde.icbc.PointSetOperatorBC(training_data.X[d], training_data.sol[d], self.physics.smb_MC,
                                                                         batch_size=min_or_none(self.params.training.mini_batch, training_data.sol[d].shape[0]), shuffle=True))
                    elif d == "u_MC":
                        training_temp.append(dde.icbc.PointSetOperatorBC(training_data.X[d], training_data.sol[d], self.physics.u_MC,
                                                                         batch_size=min_or_none(self.params.training.mini_batch, training_data.sol[d].shape[0]), shuffle=True))
                    elif d == "v_MC":
                        training_temp.append(dde.icbc.PointSetOperatorBC(training_data.X[d], training_data.sol[d], self.physics.v_MC,
                                                                         batch_size=min_or_none(self.params.training.mini_batch, training_data.sol[d].shape[0]), shuffle=True))
                    elif d == "vel_mag_MC":
                        training_temp.append(dde.icbc.PointSetOperatorBC(training_data.X[d], training_data.sol[d], self.physics.vel_mag_MC,
                                                                         batch_size=min_or_none(self.params.training.mini_batch, training_data.sol[d].shape[0]), shuffle=True))
                    elif d == "H_MC":
                        training_temp.append(dde.icbc.PointSetOperatorBC(training_data.X[d], training_data.sol[d], self.physics.H_MC,
                                                                         batch_size=min_or_none(self.params.training.mini_batch, training_data.sol[d].shape[0]), shuffle=True))
                    elif d == "sx":
                        training_temp.append(dde.icbc.PointSetOperatorBC(training_data.X[d], training_data.sol[d], self.physics.user_defined_gradient('s','x'),
                                                                         batch_size=min_or_none(self.params.training.mini_batch, training_data.sol[d].shape[0]), shuffle=True))
                    elif d == "sy":
                        training_temp.append(dde.icbc.PointSetOperatorBC(training_data.X[d], training_data.sol[d], self.physics.user_defined_gradient('s','y'),
                                                                         batch_size=min_or_none(self.params.training.mini_batch, training_data.sol[d].shape[0]), shuffle=True))
                    elif d == "dir":
                        training_temp.append(PointSetDirectionOperatorBC(training_data.X[d], training_data.sol[d], self.physics.dir,
                                                                            batch_size=min_or_none(self.params.training.mini_batch, training_data.sol[d].shape[0]), shuffle=True))
                    elif d == "dir_MC":
                        training_temp.append(PointSetDirectionOperatorBC(training_data.X[d], training_data.sol[d], self.physics.dir_MC,
                                                                            batch_size=min_or_none(self.params.training.mini_batch, training_data.sol[d].shape[0]), shuffle=True))
                    else:
                        raise ValueError(f"{d} is not found in the output_variable of the nn, and not defined")

                    # loss name
                    loss_names.append(self.params.training.additional_loss[d].name)
                    # weights
                    loss_weights.append(self.params.training.additional_loss[d].weight)
                    # append loss functions
                    loss_functions.append(self.params.training.additional_loss[d].function)
                else:
                    if d.lower() == "calvingfront":
                        training_temp.append(dde.icbc.PointSetOperatorBC(training_data.X['nx'], np.zeros_like(training_data.sol['nx']), self.physics.calving_front,
                                                                         batch_size=min_or_none(self.params.training.mini_batch, training_data.sol['nx'].shape[0]), shuffle=True))
                        # loss name
                        loss_names.append(self.params.training.additional_loss[d].name)
                        # weights
                        loss_weights.append(self.params.training.additional_loss[d].weight)
                        # append loss functions
                        loss_functions.append(self.params.training.additional_loss[d].function)

        # for losses registered with needs_true_values=True, swap the BC to a
        # raw-output version and wrap the loss, so that it receives the
        # observed data as y_true and the raw prediction as y_pred instead of
        # the DeepXDE convention (y_true = 0, y_pred = misfit). The loss list
        # is ordered as PDE residuals first, then the BCs in training_temp
        num_residuals = len(self.physics.residuals)
        for i, l in enumerate(loss_functions):
            if data_misfit.is_raw_output_loss(l):
                if i < num_residuals:
                    raise ValueError("A loss registered with needs_true_values=True cannot be applied to a PDE residual")
                bc = data_misfit.to_raw_output_bc(training_temp[i - num_residuals])
                loss_functions[i] = data_misfit.make_raw_output_loss(bc, data_misfit.get(l))
                
        # load the callable loss functions
        loss_functions = [data_misfit.get(l) for l in loss_functions]

        return training_temp, loss_names, loss_weights, loss_functions

    def update_parameters(self, params):
        """ update self.params according to the input params. If key already exists, update the value; if not, add the pair
        """
        # update self.params.param_dict from params
        self.params.param_dict.update(params)

        # call the constructor
        self.params = Parameters(self.params.param_dict)

        # setup the model
        self.setup()
        
    def _update_nn_parameters(self):
        """ assign physic.input_var, output_var, output_lb, and output_ub to nn
        """
        self.params.nn.set_parameters({"input_variables": self.physics.input_var, 
            "output_variables": self.physics.output_var, 
            "output_lb": self.physics.output_lb,
            "output_ub": self.physics.output_ub})

    def _update_ub_lb_in_nn(self, training_data):
        """ update input/output scalings parameters for nn
        """
        # automate the input scaling according to the domain
        if self.params.domain.time_dependent:
            self.params.nn.set_parameters({"input_lb": np.hstack((self.domain.geometry.geometry.bbox[0,:], self.domain.geometry.timedomain.bbox[0])),
                "input_ub": np.hstack((self.domain.geometry.geometry.bbox[1,:], self.domain.geometry.timedomain.bbox[1]))})
        else:
            self.params.nn.set_parameters({"input_lb": self.domain.geometry.bbox[0,:], "input_ub": self.domain.geometry.bbox[1,:]})

        # check if training data exceed the scaling range
        for i,d in enumerate(self.params.nn.output_variables):
            if d in training_data.sol:
                if np.max(training_data.sol[d]) > self.params.nn.output_ub[i]:
                    self.params.nn.output_ub[i] = np.max(training_data.sol[d])
                if np.min(training_data.sol[d]) < self.params.nn.output_lb[i]:
                    self.params.nn.output_lb[i] = np.min(training_data.sol[d])

        # wrap output_lb and output_ub with np.array
        self.params.nn.output_lb = np.array(self.params.nn.output_lb)
        self.params.nn.output_ub = np.array(self.params.nn.output_ub)

        # save lb and ub of output 
        self.params.param_dict.update({"manual_output_lb": dict(zip(self.params.nn.output_variables, self.params.nn.output_lb))})
        self.params.param_dict.update({"manual_output_ub": dict(zip(self.params.nn.output_variables, self.params.nn.output_ub))})
