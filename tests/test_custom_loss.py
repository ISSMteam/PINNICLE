import os
import numpy as np
import pytest
import deepxde as dde
import deepxde.backend as bkd
from deepxde.backend import backend_name
import pinnicle as pinn
from pinnicle.utils import data_misfit

weights = [7, 7, 5, 5, 3, 3, 5]

inputFileName = "Helheim_fastflow.mat"
expFileName = "fastflow_CF.exp"

# path for loading data and saving models
repoPath = os.path.dirname(__file__) + "/../examples/"
appDataPath = os.path.join(repoPath, "dataset")
path = os.path.join(appDataPath, inputFileName)
yts = 3600*24*365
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
issm["data_size"] = {"u": 4000, "v": 4000, "s": 4000, "H": 4000, "C": None, "vel": 4000}
hp["data"] = {"ISSM": issm}

# domain
hp["shapefile"] = os.path.join(repoPath, "dataset", expFileName)
hp["num_collocation_points"] = 9000

# physics
SSA = {}
SSA["scalar_variables"] = {"B": 1.26802073401e+08}
hp["equations"] = {"SSA": SSA}

# custom losses, registered like in a run script
@data_misfit.register("TEST_MISFIT_MSE")
def misfit_mse(y_true, y_pred):
    # follows the DeepXDE convention: y_true is zero, y_pred is the misfit
    return bkd.reduce_mean(bkd.square(y_pred))

@data_misfit.register("TEST_RAW_MSE", needs_true_values=True)
def raw_mse(y_true, y_pred):
    # receives the observed data as y_true and the raw prediction as y_pred
    return bkd.reduce_mean(bkd.square(y_true - y_pred))


def test_register_and_get():
    assert data_misfit.get("TEST_RAW_MSE") is raw_mse
    assert data_misfit.get("TEST_MISFIT_MSE") is misfit_mse
    assert data_misfit.is_raw_output_loss("TEST_RAW_MSE")
    assert not data_misfit.is_raw_output_loss("TEST_MISFIT_MSE")
    assert not data_misfit.is_raw_output_loss("MSE")
    assert not data_misfit.is_raw_output_loss("VEL_LOG")

def test_is_raw_output_loss_marked_callable():
    def my_loss(y_true, y_pred):
        return 0.0
    assert not data_misfit.is_raw_output_loss(my_loss)
    assert data_misfit.is_raw_output_loss(data_misfit.raw_output(my_loss))

def test_raw_output_point_set_bc():
    n = 10
    points = np.random.rand(n, 2)
    values = np.random.rand(n, 1)
    outputs = np.random.rand(n, 3)
    bc = data_misfit.RawOutputPointSetBC(points, values, component=0)
    # the raw prediction is returned, not the misfit values - outputs
    assert np.allclose(bkd.to_numpy(bc.error(None, None, bkd.as_tensor(outputs), 0, n)), outputs[:, 0:1])

def test_raw_output_point_set_operator_bc():
    n = 10
    points = np.random.rand(n, 2)
    values = np.random.rand(n, 1)
    outputs = np.random.rand(n, 3)
    bc = data_misfit.RawOutputPointSetOperatorBC(points, values, lambda inputs, outputs, X: outputs[:, 2:3])
    assert np.allclose(bkd.to_numpy(bc.error(None, None, bkd.as_tensor(outputs), 0, n)), outputs[:, 2:3])

def test_to_raw_output_bc():
    n = 10
    points = np.random.rand(n, 2)
    values = np.random.rand(n, 1)
    bc = data_misfit.to_raw_output_bc(dde.icbc.PointSetBC(points, values, component=0))
    assert type(bc) == data_misfit.RawOutputPointSetBC
    assert bc.component == 0
    assert np.allclose(bkd.to_numpy(bc.values), values)

    bc = data_misfit.to_raw_output_bc(dde.icbc.PointSetOperatorBC(points, values, lambda inputs, outputs, X: outputs))
    assert type(bc) == data_misfit.RawOutputPointSetOperatorBC

    # conversion of an already converted BC is a no-op
    assert data_misfit.to_raw_output_bc(bc) is bc

    # other BC types can not be converted
    class DummyBC:
        pass
    with pytest.raises(ValueError):
        data_misfit.to_raw_output_bc(DummyBC())

def test_make_raw_output_loss():
    n = 10
    points = np.random.rand(n, 2)
    values = np.random.rand(n, 1)
    outputs = np.random.rand(n, 1)
    bc = dde.icbc.PointSetBC(points, values, component=0)
    loss = data_misfit.make_raw_output_loss(bc, raw_mse)
    # y_true is ignored, the observed data comes from the BC through the closure
    assert np.isclose(float(bkd.to_numpy(loss(bkd.zeros_like(bc.values), bkd.as_tensor(outputs)))),
                      np.mean((values - outputs) ** 2))

@pytest.mark.skipif(backend_name not in ["pytorch", "paddle"], reason="mini-batch is only supported for pytorch and paddle")
def test_make_raw_output_loss_mini_batch():
    n = 10
    points = np.random.rand(n, 2)
    values = np.random.rand(n, 1)
    outputs = np.random.rand(n, 1)
    bc = data_misfit.RawOutputPointSetBC(points, values, component=0, batch_size=4, shuffle=False)
    batch_indices = np.arange(4)
    bc.batch_indices = batch_indices
    loss = data_misfit.make_raw_output_loss(bc, raw_mse)
    # the observed data follows the current mini-batch, like the prediction does
    assert np.isclose(float(bkd.to_numpy(loss(bkd.zeros_like(bc.values[batch_indices]), bkd.as_tensor(outputs[:4])))),
                      np.mean((values[:4] - outputs[:4]) ** 2))

def test_pinn_with_raw_output_additional_loss():
    hp_local = dict(hp)
    hp_local["random_seed"] = 1234
    vel_loss = {}
    vel_loss["name"] = "vel test"
    vel_loss["function"] = "TEST_RAW_MSE"
    vel_loss["weight"] = 1.0
    hp_local["additional_loss"] = {"vel": vel_loss}
    experiment = pinn.PINN(params=hp_local)

    num_residuals = len(experiment.physics.residuals)
    i = experiment.loss_names.index("vel test")
    # the operator BC of the 'vel' term is swapped to the raw-output version
    assert type(experiment.training_data[i - num_residuals]) == data_misfit.RawOutputPointSetOperatorBC
    # its loss entry is wrapped to a callable, all other entries keep the DeepXDE convention
    assert callable(experiment.params.training.loss_functions[i])
    for j, l in enumerate(experiment.params.training.loss_functions):
        if j != i:
            assert l == "MSE"

def test_pinn_with_raw_output_loss_on_data_term():
    hp_local = dict(hp)
    hp_local["random_seed"] = 1234
    # the loss list must have one entry per term, PDE residuals first, so
    # first build the model once to get the number of terms and their order
    probe = pinn.PINN(params=hp_local)
    num_terms = len(probe.loss_names)
    i = probe.loss_names.index("u")
    num_residuals = len(probe.physics.residuals)

    hp_local["loss_functions"] = ["MSE"]*num_terms
    hp_local["loss_functions"][i] = "TEST_RAW_MSE"
    experiment = pinn.PINN(params=hp_local)

    # the PointSetBC of the 'u' data term is swapped to the raw-output version
    assert type(experiment.training_data[i - num_residuals]) == data_misfit.RawOutputPointSetBC
    assert callable(experiment.params.training.loss_functions[i])
    for j, l in enumerate(experiment.params.training.loss_functions):
        if j != i:
            assert l == "MSE"

def test_pinn_raw_output_loss_list_is_saved_and_rebuilt(tmp_path):
    hp_local = dict(hp)
    hp_local["random_seed"] = 1234
    probe = pinn.PINN(params=hp_local)
    num_terms = len(probe.loss_names)
    i = probe.loss_names.index("u")
    num_residuals = len(probe.physics.residuals)

    # raw-output loss in a loss_functions list, plus a raw-output additional loss
    loss_list = ["MSE"]*num_terms
    loss_list[i] = "TEST_RAW_MSE"
    hp_local["loss_functions"] = list(loss_list)
    hp_local["additional_loss"] = {"vel": {"name": "vel test", "function": "TEST_RAW_MSE", "weight": 1.0}}
    experiment = pinn.PINN(params=hp_local)
    j = experiment.loss_names.index("vel test")

    def assert_raw_bcs(e):
        assert type(e.training_data[i - num_residuals]) == data_misfit.RawOutputPointSetBC
        assert type(e.training_data[j - num_residuals]) == data_misfit.RawOutputPointSetOperatorBC

    assert_raw_bcs(experiment)
    # the settings keep the registered names: no callables, no appended additional losses
    assert experiment.params.param_dict["loss_functions"] == loss_list

    # the settings can be saved and loaded back, as train() does with is_save=True
    experiment.save_setting(path=tmp_path)
    assert pinn.utils.load_dict_from_json(tmp_path, "params.json")["loss_functions"] == loss_list

    # rebuilding the model converts the raw-output terms again
    experiment.update_parameters({})
    assert_raw_bcs(experiment)
    assert experiment.params.param_dict["loss_functions"] == loss_list
    assert_raw_bcs(pinn.PINN(loadFrom=tmp_path))

def test_pinn_rejects_raw_output_loss_on_residual():
    hp_local = dict(hp)
    hp_local["random_seed"] = 1234
    hp_local["loss_functions"] = ["TEST_RAW_MSE", "MSE", "MSE", "MSE", "MSE", "MSE", "MSE", "MSE"]
    with pytest.raises(ValueError):
        pinn.PINN(params=hp_local)

@pytest.mark.skipif(backend_name not in ["pytorch", "paddle"], reason="mini-batch is only supported for pytorch and paddle")
def test_pinn_train_raw_output_loss_with_mini_batch():
    hp_local = dict(hp)
    hp_local["random_seed"] = 1234
    hp_local["mini_batch"] = 1000
    vel_loss = {}
    vel_loss["name"] = "vel test"
    vel_loss["function"] = "TEST_RAW_MSE"
    vel_loss["weight"] = 1.0
    hp_local["additional_loss"] = {"vel": vel_loss}
    experiment = pinn.PINN(params=hp_local)
    num_residuals = len(experiment.physics.residuals)
    i = experiment.loss_names.index("vel test")
    assert type(experiment.training_data[i - num_residuals]) == data_misfit.RawOutputPointSetOperatorBC
    # two training steps with the mini-batch resampler active
    experiment.train(iterations=2)