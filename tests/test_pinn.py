import os
import pinnicle as pinn
import numpy as np
import deepxde as dde
from deepxde.backend import backend_name
from pinnicle.utils import data_misfit, plot_nn
import pytest
import warnings

weights = [7, 7, 5, 5, 3, 3, 5]

inputFileName="Helheim_fastflow.mat"
expFileName = "fastflow_CF.exp"

# path for loading data and saving models
repoPath = os.path.dirname(__file__) + "/../examples/"
appDataPath = os.path.join(repoPath, "dataset")
path = os.path.join(appDataPath, inputFileName)
ftpath = os.path.join(appDataPath, "flightTracks.mat")
cfpath = os.path.join(appDataPath, "Helheim_calvingfront.mat")
yts =3600*24*365
loss_weights = [10**(-w) for w in weights]
loss_weights[2] = loss_weights[2] * yts*yts
loss_weights[3] = loss_weights[3] * yts*yts

hp = {}
# General parameters
hp["epochs"] = [10]
hp["loss_weights"] = loss_weights
hp["learning_rate"] = 0.001
hp["loss_functions"] = "MSE"
hp["is_save"] = False

# NN
hp["activation"] = "tanh"
hp["initializer"] = "Glorot uniform"
hp["num_neurons"] = 10
hp["num_layers"] = 4

# data
issm = {}
issm["data_path"] = path

# domain
hp["shapefile"] = os.path.join(repoPath, "dataset", expFileName)
hp["num_collocation_points"] = 9000

# physics
SSA = {}
SSA["scalar_variables"] = {"B":1.26802073401e+08}
hp["equations"] = {"SSA":SSA}

# extension of the saved model:
if backend_name == "tensorflow":
    extension = "weights.h5"
elif backend_name == "pytorch":
    extension = "pt"
elif backend_name == "paddle":
    extension = "pdparams"

def test_compile_no_data():
    hp_local = dict(hp)
    issm["data_size"] = {}
    hp_local["data"] = {"ISSM":issm}
    hp_local["random_seed"] = 1234
    experiment = pinn.PINN(params=hp_local)
    experiment.compile()
    assert experiment.loss_names == ['fSSA1', 'fSSA2']
    assert experiment.params.nn.output_variables == ['u', 'v', 's', 'H', 'C']
    assert experiment.params.nn.output_lb[0]<0.0
    assert experiment.params.nn.output_ub[0]>0.0
    assert experiment.params.nn.output_lb[1]<0.0
    assert experiment.params.nn.output_ub[1]>0.0

@pytest.mark.skipif(backend_name in ["jax"], reason="L-BFGS is not implemented in deepxde for jax")
def test_compile_LBFGS():
    hp_local = dict(hp)
    issm["data_size"] = {}
    hp_local["data"] = {"ISSM":issm}
    hp_local["random_seed"] = 1234
    hp_local["optimizers"] = "L-BFGS"

    experiment = pinn.PINN(params=hp_local)
    experiment.compile()
    assert experiment.model.opt_name == "L-BFGS"

def test_random_seed():
    with pytest.warns(UserWarning):
        experiment = pinn.PINN(params=hp)
        warnings.warn("Random seed is undefined by user (None). Generating random seed...", UserWarning)
    with pytest.raises(TypeError):
        hp["random_seed"] = '1234'
        experiment = pinn.PINN(params=hp)
    with pytest.raises(ValueError):
        hp["random_seed"] = -1
        experiment = pinn.PINN(params=hp)
    with pytest.raises(ValueError):
        hp["random_seed"] = 10000
        experiment = pinn.PINN(params=hp)
    hp["random_seed"] = 1234
    experiment = pinn.PINN(params=hp)
    experiment.compile()
    assert type(experiment.params.training.random_seed) == int
    assert experiment.params.training.random_seed == 1234

def test_add_loss():
    hp_local = dict(hp)
    # additional loss
    vel_loss = {}
    vel_loss['name'] = "vel log"
    vel_loss['function'] = "VEL_LOG"
    vel_loss['weight'] = 1.0
    hp_local["additional_loss"] = {"vel":vel_loss, "sx":{"function":"MSE"},"sy":{"function":"MAE"}}
    issm["data_size"] = {"u":4000, "v":4000, "s":4000, "H":4000, "C":None}
    fakeflighttrack = {}
    fakeflighttrack["data_path"] = ftpath
    fakeflighttrack["data_size"] = {"sx":"Max", "sy":"MAX"}
    fakeflighttrack["name_map"] = {"sx":"thickness", "sy":"x"}
    fakeflighttrack["source"] = "mat"
    hp_local["data"] = {"ISSM": issm}
    experiment = pinn.PINN(params=hp_local)
    assert len(experiment.training_data) == 5
    assert type(experiment.training_data[-1]) == dde.icbc.boundary_conditions.PointSetBC
    assert len(experiment.loss_names) == 7
    assert len(experiment.params.training.loss_weights) == 7
    assert experiment.params.training.loss_functions == ["MSE"]*7

    issm["data_size"] = {"u":4000, "v":4000, "s":4000, "H":4000, "C":None, "vel":4000}
    hp_local["data"] = {"ISSM": issm, "ft": fakeflighttrack}
    experiment = pinn.PINN(params=hp_local)
    assert len(experiment.training_data) == 8
    assert type(experiment.training_data[-1]) == dde.icbc.boundary_conditions.PointSetOperatorBC
    assert len(experiment.loss_names) == 10
    assert len(experiment.params.training.loss_weights) == 10
    assert len(experiment.params.training.loss_functions) == 10
    assert experiment.params.training.loss_functions == ["MSE"]*7 + [data_misfit.get("VEL_LOG")] + ["MSE", "MAE"]

    vel_loss['function'] = "MAPE"
    hp_local["additional_loss"] = {"vel":vel_loss}
    experiment = pinn.PINN(params=hp_local)
    assert experiment.params.training.loss_functions == ["MSE"]*7 + [data_misfit.get("MAPE")]

    @data_misfit.register("MY_LOSS", needs_true_values=True)
    def my_loss(y_true, y_pred):
        return 1.234
    vel_loss['function'] = "MY_LOSS"
    hp_local["additional_loss"] = {"vel":vel_loss}
    experiment = pinn.PINN(params=hp_local)
    assert len(experiment.params.training.loss_functions) == 8
    assert data_misfit.get("MY_LOSS")(1,2) == 1.234

def test_save_and_load_setting(tmp_path):
    experiment = pinn.PINN(params=hp)
    experiment.save_setting(path=tmp_path)
    assert experiment.params.param_dict == experiment.load_setting(path=tmp_path)
    assert os.path.isdir(f"{tmp_path}/pinn/")
    experiment2 = pinn.PINN(loadFrom=tmp_path)
    assert experiment.params.param_dict == experiment2.params.param_dict
    with pytest.raises(Exception):
        experiment3 = pinn.PINN(loadFrom="notexist")

def test_update_parameters():
    experiment = pinn.PINN(params=hp)
    experiment.update_parameters({})
    assert experiment.params.param_dict == hp
    experiment.update_parameters({"add_param": 1})
    assert experiment.params.param_dict["add_param"] == 1
    experiment.update_parameters({"add_param": 2})
    assert experiment.params.param_dict["add_param"] == 2

@pytest.mark.skipif(backend_name in ["jax"], reason="save model is not implemented in deepxde for jax")
def test_find_closest_model_file(tmp_path):
    experiment = pinn.PINN(params=hp)
    model_dir = tmp_path / "pinn"
    with pytest.raises(FileNotFoundError):
        experiment.find_closest_model_file(tmp_path)

    model_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        experiment.find_closest_model_file(
            path=tmp_path,
            subfolder="pinn",
            name="model",
            epochs=500,
            fileformat=extension,
            )

    (model_dir / f"model-1000.{extension}").touch()
    result = experiment.find_closest_model_file(
        path=tmp_path,
        epochs=2000,
        fileformat=extension,
    )
    assert result == str(model_dir / f"model-1000.{extension}")

    (model_dir / f"model-2000.{extension}").touch()
    result = experiment.find_closest_model_file(
            path=tmp_path,
            epochs=2000,
            fileformat=extension,
            )
    assert result == str(model_dir / f"model-2000.{extension}")

def test_train_only_data():
    hp_local = dict(hp)
    hp_local["is_parallel"] = False
    hp_local["is_save"] = False
    hp_local["num_collocation_points"] = 100
    issm["data_size"] = {"u":100, "v":100, "s":100, "H":100}
    hp_local["num_neurons"] = [4,10]
    hp_local["data"] = {"ISSM": issm}
    dummy = {}
    dummy["output"] = ['v', 'H']
    dummy["output_lb"] =[-1.0, 0.0]
    dummy["output_ub"] =[1.0, 1.0]
    hp_local["equations"] = {"DUMMY":dummy}
    experiment = pinn.PINN(params=hp_local)
    experiment.compile()
    experiment.train()
    assert experiment.loss_names == ['v', 'H']

@pytest.mark.skipif(backend_name in ["jax"], reason="inverse time decay is not implemented in deepxde for jax")
def test_train():
    hp_local = dict(hp)
    hp_local["is_save"] = False
    hp_local["num_collocation_points"] = 100
    issm["data_size"] = {"u":100, "v":100, "s":100, "H":100, "C":None}
    hp_local["data"] = {"ISSM Light": issm}
    hp_local["equations"] = {"SSA":SSA}
    experiment = pinn.PINN(params=hp_local)
    experiment.compile(decay=("inverse time", 5, 0.3))
    experiment.train()
    assert experiment.loss_names == ['fSSA1', 'fSSA2', 'u', 'v', 's', 'H', 'C']

@pytest.mark.skipif(backend_name in ["jax"], reason="L-BFGS is not implemented in deepxde for jax")
def test_train_series():
    hp_local = dict(hp)
    hp_local["is_save"] = False
    hp_local["num_collocation_points"] = 100
    issm["data_size"] = {"u":100, "v":100, "s":100, "H":100, "C":None}
    hp_local["data"] = {"ISSM Light": issm}
    hp_local["equations"] = {"SSA":SSA}
    hp_local["epochs"] = [10, 10]
    hp_local["optimizers"] = ["adam", "L-BFGS"]
    experiment = pinn.PINN(params=hp_local)
    experiment.compile()
    experiment.train()
    assert experiment.loss_names == ['fSSA1', 'fSSA2', 'u', 'v', 's', 'H', 'C']

@pytest.mark.skipif(backend_name in ["jax"], reason="inverse time decay is not implemented in deepxde for jax")
def test_train_decay():
    hp_local = dict(hp)
    hp_local["is_save"] = False
    hp_local["num_collocation_points"] = 100
    issm["data_size"] = {"u":None, "v":100, "s":100, "H":100, "C":None}
    hp_local["data"] = {"ISSM": issm}
    hp_local["equations"] = {"SSA":SSA}
    hp_local["decay_steps"] = 5
    hp_local["decay_rate"]= 0.3
    experiment = pinn.PINN(params=hp_local)
    experiment.compile()
    experiment.train()
    assert experiment.loss_names == ['fSSA1', 'fSSA2', 'u', 'v', 's', 'H', 'C']

@pytest.mark.skipif(backend_name in ["jax"], reason="There is a bug in deepxde (jax backend), when assigning a list of activation function, it reads in as a tuple!")
def test_fft_training(tmp_path):
    hp_local = dict(hp)
    hp_local['fft'] = True
    hp_local["is_save"] = True
    hp_local["save_path"] = str(tmp_path)
    hp_local["num_collocation_points"] = 10
    hp_local["sigma"] = [1.0, 10.0]
    issm["data_size"] = {"u":10, "v":10, "s":10, "H":10, "C":None}
    hp_local["data"] = {"ISSM": issm}
    hp_local["equations"] = {"SSA":SSA}
    hp_local["epochs"] = 10
    experiment = pinn.PINN(params=hp_local)
    experiment.save_setting(path=tmp_path)
    assert experiment.params.param_dict == experiment.load_setting(path=tmp_path)
    assert experiment.params.nn.B is None
    assert os.path.isdir(f"{tmp_path}/pinn/")
    experiment2 = pinn.PINN(loadFrom=tmp_path)
    assert experiment.params.param_dict == experiment2.params.param_dict
    assert len(experiment2.params.nn.B) == 2
    assert len(experiment2.params.nn.B[1]) == 20    
    assert experiment2.params.nn.num_layers == 4
    experiment.compile()
    experiment.train(iterations=10)
    assert experiment.loss_names == ['fSSA1', 'fSSA2', 'u', 'v', 's', 'H', 'C']
    experiment.load_model(path=tmp_path, epochs=hp_local['epochs'])
    
@pytest.mark.skipif(backend_name in ["jax"], reason="There is a bug in deepxde (jax backend), when assigning a list of activation function, it reads in as a tuple!")
def test_fft_timedependent_training(tmp_path):
    hp_local = dict(hp)
    hp_local['fft'] = True
    hp_local["time_dependent"] = True
    hp_local["is_save"] = True
    hp_local["save_path"] = str(tmp_path)
    hp_local["num_collocation_points"] = 10
    hp_local["sigma"] = [1.0, 10.0]
    hp_local["time_sigma"] = [1.0, 10.0]
    hp_local["start_time"] = 0
    hp_local["end_time"] = 1
    issm["data_size"] = {"u":10, "v":10, "H":10}
    hp_local["data"] = {"ISSM": issm}
    hp_local["equations"] = {"Mass transport":{}}
    hp_local["epochs"] = 10
    experiment = pinn.PINN(params=hp_local)
    experiment.save_setting(path=tmp_path)
    assert experiment.params.param_dict == experiment.load_setting(path=tmp_path)
    assert experiment.params.nn.B is None
    assert experiment.params.nn.time_B is None
    assert os.path.isdir(f"{tmp_path}/pinn/")
    experiment2 = pinn.PINN(loadFrom=tmp_path)
    assert experiment.params.param_dict == experiment2.params.param_dict
    assert len(experiment2.params.nn.B) == 2
    assert len(experiment2.params.nn.B[1]) == 20 
    assert len(experiment2.params.nn.time_B) == 1
    assert len(experiment2.params.nn.time_B[0]) == 20     
    assert experiment2.params.nn.num_layers == 4
    experiment.compile()
    experiment.train(iterations=10)
    assert experiment.loss_names == ['fMass transport', 'u', 'v', 'H']
    experiment.load_model(path=tmp_path, epochs=hp_local['epochs'])

@pytest.mark.skipif(backend_name in ["jax"], reason="calving front boundary is not implemented for jax")
def test_train_calvingfront():
    hp_local = dict(hp)
    hp_local["is_save"] = False
    hp_local["num_collocation_points"] = 10
    issm["data_size"] = {"u":10, "v":10, "s":10, "H":10, "C":None, "vel":10}
    hp_local["num_neurons"] = [4,10]
    # data
    cfdata = {}
    cfdata["data_path"] = cfpath
    cfdata["data_size"] = {"nx":20, "ny":20}
    cfdata["source"] = "mat"
    hp_local["data"] = {"ISSM": issm, "cf":cfdata}
    hp_local["equations"] = {"SSA":SSA, "CalvingFront": {}}
    # additional loss
    cf = {}
    cf['name'] = "cf"
    cf['weight'] = 1.0
    hp_local["additional_loss"] = {"CalvingFront":cf}
    experiment = pinn.PINN(params=hp_local)
    experiment.compile()
    experiment.train()
    assert experiment.loss_names == ['fSSA1', 'fSSA2', 'u', 'v', 's', 'H', 'C', 'nx','ny','cf']

@pytest.mark.skipif(backend_name in ["jax"], reason="save model is not implemented in deepxde for jax")
def test_train_PFNN():
    hp_local = dict(hp)
    hp_local["is_parallel"] = True
    hp_local["is_save"] = False
    hp_local["num_collocation_points"] = 10
    issm["data_size"] = {"u":10, "v":10, "s":10, "H":10, "C":None, "vel":10}
    hp_local["num_neurons"] = [4,10]
    hp_local["data"] = {"ISSM": issm}
    # additional loss
    vel_loss = {}
    vel_loss['name'] = "vel log"
    vel_loss['function'] = "VEL_LOG"
    vel_loss['weight'] = 1.0
    hp_local["additional_loss"] = {"vel":vel_loss}
    experiment = pinn.PINN(params=hp_local)
    experiment.compile()
    experiment.train()
    assert experiment.loss_names == ['fSSA1', 'fSSA2', 'u', 'v', 's', 'H', 'C', "vel log"]
    assert experiment.params.nn.num_layers == 2
    if backend_name == "pytorch" or backend_name == "paddle":
        assert len(experiment.model.net.layers) == 3
        assert len(experiment.model.net.layers[0]) == 5
        assert len(experiment.model.net.layers[1]) == 5
        assert len(experiment.model.net.layers[2]) == 5
        assert len(list(experiment.model.net.parameters())) == 30
    else:
        assert len(experiment.model.net.layers) == 5*(2+1)
        assert len(experiment.model.net.trainable_weights) == 30

@pytest.mark.skipif(backend_name in ["jax"], reason="save model is not implemented in deepxde for jax")
def test_save_and_load_train(tmp_path):
    hp_local = dict(hp)
    hp_local["save_path"] = str(tmp_path)
    hp_local["is_save"] = True
    hp_local["model_name"] = 'model-save-test'
    hp_local["is_plot"] = True
    hp_local["num_collocation_points"] = 10
    issm["data_size"] = {"u":10, "v":10, "s":10, "H":10, "C":None, "vel":10}
    hp_local["data"] = {"ISSM": issm}
    hp_local["is_parallel"] = False
    hp_local["epochs"] = [10]
    # additional loss
    vel_loss = {}
    vel_loss['name'] = "vel log"
    vel_loss['function'] = "VEL_LOG"
    vel_loss['weight'] = 1.0
    hp_local["additional_loss"] = {"vel":vel_loss, "sx":{"function":"MSE"},"sy":{"function":"MAE"}}
    hp_local["manual_output_lb"] = {'s':5000}
    hp_local["manual_output_ub"] = {'H':-10}
    experiment = pinn.PINN(params=hp_local)
    experiment.compile()
    experiment.train()
    assert experiment.loss_names == ['fSSA1', 'fSSA2', 'u', 'v', 's', 'H', 'C', "vel log"]
    assert os.path.isfile(f"{tmp_path}/pinn/model-save-test-10.{extension}")
    experiment_load = pinn.PINN(params=hp_local)
    experiment_load.load_model(path=tmp_path, fileformat=extension)
    assert np.all(experiment_load.model.predict(experiment.model_data.X['u'])==experiment.model.predict(experiment.model_data.X['u']))
    assert np.all([k in experiment_load.params.nn.output_variables for k in experiment_load.params.param_dict["manual_output_lb"].keys()])
    assert np.all([k in experiment_load.params.nn.output_variables for k in experiment_load.params.param_dict["manual_output_ub"].keys()])
    assert experiment_load.params.param_dict["manual_output_ub"]["H"] > -10
    assert experiment_load.params.param_dict["manual_output_lb"]["s"] < 5000
    # {'u': np.float64(-0.00031709791983764585), 'v': np.float64(-0.00031709791983764585), 's': np.float64(-1000.0), 'H': np.float64(-20.0), 'C': np.float64(1e-06)}
    # {'u': np.float64(0.00031709791983764585), 'v': np.float64(0.00031709791983764585), 's': np.float64(3600.0), 'H': np.float64(1360.382674708082), 'C': np.float64(10000.0)}

@pytest.mark.skipif(backend_name in ["jax"], reason="save model is not implemented in deepxde for jax")
def test_train_with_callbacks(tmp_path):
    hp_local = dict(hp)
    hp_local["save_path"] = str(tmp_path)
    hp_local["is_save"] = True
    hp_local["num_collocation_points"] = 100
    issm["data_size"] = {"u":100, "v":100, "s":100, "H":10, "C":None, "vel":100}
    hp_local["data"] = {"ISSM": issm}
    # additional loss
    vel_loss = {}
    vel_loss['name'] = "vel log"
    vel_loss['function'] = "VEL_LOG"
    vel_loss['weight'] = 1.0
    hp_local["additional_loss"] = {"vel":vel_loss}
    # callbacks
    hp_local["min_delta"] = 1e10
    hp_local["period"] = 5
    hp_local["patience"] = 8
    hp_local["checkpoint"] = True
    hp_local["checkpoint_interval"] = 3
    hp_local["checkpoint_save_better_only"] = True
    hp_local["mini_batch"] = 50
    experiment = pinn.PINN(params=hp_local)
    experiment.compile()
    experiment.train()
    assert experiment.loss_names == ['fSSA1', 'fSSA2', 'u', 'v', 's', 'H', 'C', "vel log"]
    assert os.path.isfile(f"{tmp_path}/pinn/model-checkpoint-3.{extension}")
    assert not os.path.isfile(f"{tmp_path}/pinn/model-checkpoint-6.{extension}")
    assert not os.path.isfile(f"{tmp_path}/pinn/model-checkpoint-9.{extension}")
    assert not os.path.isfile(f"{tmp_path}/pinn/model-{hp_local['epochs']}.{extension}")
    assert experiment.training_data[0].points.shape[0] == 100
    assert experiment.training_data[3].points.shape[0] == 10
    if backend_name in ["pytorch", "paddle"]:
        assert experiment.training_data[0].batch_indices.shape[0] == 50
        assert experiment.training_data[3].batch_indices.shape[0] == 10
    else:
        assert not hasattr(experiment.training_data[0], 'batch_indices')

def test_only_callbacks(tmp_path):
    hp_local = dict(hp)
    hp_local["save_path"] = str(tmp_path)
    hp_local["num_collocation_points"] = 100
    issm["data_size"] = {"u":100, "v":"MAX", "s":100, "H":10, "C":None, "vel":100}
    hp_local["data"] = {"ISSM": issm}
    hp_local["min_delta"] = 1e10
    hp_local["period"] = 5
    hp_local["patience"] = 8
    hp_local["checkpoint"] = True
    hp_local["mini_batch"] = 50
    experiment = pinn.PINN(params=hp_local)
    experiment.compile()
    callbacks = experiment.update_callbacks()
    assert callbacks is not None
    assert callbacks[2].pde_points

    if backend_name in ["pytorch", "paddle"]:
        assert len(callbacks) == 4
        assert experiment.training_data[0].batch_indices.shape[0] == 50
        assert experiment.training_data[3].batch_indices.shape[0] == 10
        assert callbacks[3].bc_points
    else:
        assert len(callbacks) == 3
        assert not hasattr(experiment.training_data[0], 'batch_indices')

@pytest.mark.skipif(backend_name=="jax", reason="plot_prediection is not implemented for jax")
def test_plot(tmp_path):
    hp_local = dict(hp)
    hp_local["save_path"] = str(tmp_path)
    hp_local["is_save"] = True
    issm["data_size"] = {"u":10, "v":10, "s":10, "H":10, "C":None}
    hp_local["data"] = {"ISSM": issm}
    experiment = pinn.PINN(params=hp_local)
    experiment.compile()
    assert experiment.plot_predictions(X_ref=experiment.model_data.data["ISSM"].X_dict, 
                                       sol_ref=experiment.model_data.data["ISSM"].data_dict, 
                                       resolution=10) is None
    X_ref = np.hstack((experiment.model_data.data["ISSM"].X_dict['x'].flatten()[:,None], 
                       experiment.model_data.data["ISSM"].X_dict['y'].flatten()[:,None]))
    assert experiment.plot_predictions(X_ref=X_ref, 
                                       sol_ref=experiment.model_data.data["ISSM"].data_dict, 
                                       resolution=10, absvariable=['C']) is None
    X, Y, im_data, axs = plot_nn(experiment, experiment.model_data.data["ISSM"].data_dict, resolution=10);
    assert X.shape == (10,10)
    assert Y.shape == (10,10)
    assert len(im_data) == 5
    assert im_data['u'].shape == (10,10) 

    thickness = {}
    hp_local["equations"] = {"Mass transport":thickness}
    hp_local["num_collocation_points"] = 10
    hp_local["time_dependent"] = True
    hp_local["start_time"] = 0
    hp_local["end_time"] = 1
    experiment = pinn.PINN(params=hp_local)
    experiment.compile()
    y = experiment.model.predict(experiment.model_data.X['u'], operator=experiment.physics.operator("mass transport"))
    assert experiment.plot_predictions(X_ref=experiment.model_data.data["ISSM"].X_dict,
            sol_ref=experiment.model_data.data["ISSM"].data_dict,
            resolution=10) is None

