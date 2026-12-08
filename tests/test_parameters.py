import pytest
from deepxde.backend import backend_name
from pinnicle.parameter import DataParameter, SingleDataParameter, NNParameter, DomainParameter, PhysicsParameter, Parameters, EquationParameter, TrainingParameter
from pinnicle.physics import SSAEquationParameter, DummyEquationParameter

yts = 3600*24*365.0

def test_domain_parameter():
    d = DomainParameter()
    assert hasattr(d, "param_dict"), "Default attribute 'param_dict' not found"

    newat = {"feature_not_exist_1":1, "feature_not_exist_2": [2,3,4]}
    d.set_parameters(newat)
    assert not d.has_keys(newat)

    d._add_parameters(newat)
    assert d.has_keys(newat)

    timedep = {'time_dependent':True, 'start_time':0, 'end_time':10}
    d = DomainParameter(timedep)

    assert d.end_time == 10
    with pytest.raises(Exception):
        timedep = {'time_dependent':True, 'start_time':10, 'end_time':1}
        d = DomainParameter(timedep)

    with pytest.raises(Exception):
        shapenotdefine = {'shapebox':[]}
        d = DomainParameter(shapenotdefine)

    with pytest.raises(Exception):
        shapenotdefine = {'shapebox':[2,1,4,3]}
        d = DomainParameter(shapenotdefine)

def test_single_data_parameter():
    issm = {"data_path":"./", "data_size":{"u":4000, "v":None}}
    d = SingleDataParameter(issm)
    assert hasattr(d, "param_dict"), "Default attribute 'param_dict' not found"
    assert d.name_map["u"] == "u"
    assert d.name_map["v"] == "v"
    assert d.source == "ISSM"
    assert [d.X_map[k] == k for k in ["x","y","t"]]
    assert d.default_time is None

    mat = {"data_path":"./", "data_size":{"u":4000, "v":None}, "source":"mat", "X_map":{"x":"y"}, "default_time":1, "scaling":{"u":100}}
    d = SingleDataParameter(mat)
    assert d.name_map["u"] == "u"
    assert d.name_map["v"] == "v"
    assert d.source == "mat"
    assert d.X_map["x"] == "y"
    assert "y" not in d.X_map
    assert d.default_time == 1
    assert d.scaling["u"] == 100
    assert d.scaling["v"] == 1

    with pytest.raises(Exception):
        unknown = {"source": "unknown"}
        d = SingleDataParameter(unknown)

def test_data_parameter():
    hp = {}
    issm = {"data_path":"./", "data_size":{"u":4000, "v":None}}
    issmlight = {"data_path":"./", "data_size":{"u":4000, "v":None}, "source":"ISSM Light"}
    mat = {"data_path":"./", "data_size":{"u":4000, "v":None}, "source":"mat"}
    h5 = {"data_path":"./", "data_size":{"u":4000, "v":None}, "source":"h5"}
    hp["data"] = {"mymat": mat, "myISSM": issm, "myh5":h5, "myISSMLight":issmlight}

    d = DataParameter(hp)
    assert hasattr(d, "param_dict"), "Default attribute 'param_dict' not found"
    assert hasattr(d, "data"), "attribute 'data' not found" 
    assert d.data["myISSM"].source == "ISSM"
    assert d.data["myISSMLight"].source == "ISSM Light"
    assert d.data["mymat"].source == "mat"
    assert d.data["myh5"].source == "h5"

    with pytest.raises(Exception):
        nopath = {}
        hp_local = {}
        hp_local["data"] = {"nopath":nopath}
        d = DataParameter(hp_local)

def test_nn_parameter():
    d = NNParameter()
    assert hasattr(d, "param_dict"), "Default attribute 'param_dict' not found"

    assert not d.is_input_scaling()
    d.input_lb = 1
    d.input_ub = 10
    assert d.is_input_scaling()
    assert not d.is_output_scaling()

    d.output_lb = 1
    d.output_ub = 10
    assert d.is_output_scaling()

    d = NNParameter({"num_neurons":[1,2,3]})
    assert d.num_layers == 3
    assert d.input_size == 0

    d = NNParameter({"fft":True})
    assert d.input_size == 2*d.num_fourier_feature
    assert isinstance(d.sigma, list)
    assert d.is_input_scaling()
    assert d.B is None

    d = NNParameter({"fft":True, "num_fourier_feature":4, "B":[[1,2,3,4]]})
    assert d.B is not None
    # each invalid case needs its own `raises` block: a second statement in the same block never runs
    with pytest.raises(TypeError):
        d = NNParameter({"fft":True, "num_fourier_feature":4, "B":1})
    with pytest.raises(ValueError):
        d = NNParameter({"fft":True, "num_fourier_feature":4, "B":[[1,2]]})

    d = NNParameter({"fft":True, "time_dependent":True, "num_time_fourier_feature":4, "time_B":[[1,2,3,4]]})
    assert d.time_B is not None
    with pytest.raises(TypeError):
        d = NNParameter({"fft":True, "time_dependent":True, "num_time_fourier_feature":4, "time_B":1})
    with pytest.raises(ValueError):
        d = NNParameter({"fft":True, "time_dependent":True, "num_time_fourier_feature":4, "time_B":[[1,2]]})

    d = NNParameter({"fft":True, "time_dependent":True})
    assert d.input_size == (2*d.num_fourier_feature + 2*d.num_time_fourier_feature)
    assert isinstance(d.sigma, list)
    assert isinstance(d.time_sigma, list)
    assert d.is_input_scaling()
    assert d.B is None
    assert d.time_B is None

    with pytest.raises(Exception):
        d = NNParameter({"fft":True, "is_parallel":True})

    d = NNParameter({"fft":True, "sigma":[1,10], "num_neurons":23, "num_layers":3})
    assert d.sigma_size == 2
    assert d.input_size == 2*d.num_fourier_feature*d.sigma_size
    assert isinstance(d.num_neurons, list)
    assert d.num_layers == 3
    assert len(d.num_neurons) == d.num_layers
    assert d.num_neurons[-1] == 23
    
    d = NNParameter({"fft":True, "time_dependent":True, "sigma":[1,10], "time_sigma":[1,10], "num_neurons":23, "num_layers":3})
    assert d.sigma_size == 2
    assert d.time_sigma_size == 2
    assert d.input_size == (2*d.num_fourier_feature*d.sigma_size + 2*d.num_time_fourier_feature*d.time_sigma_size)
    assert isinstance(d.num_neurons, list)
    assert d.num_layers == 3
    assert len(d.num_neurons) == d.num_layers
    assert d.num_neurons[-1] == 23

def test_parameters():
    p = Parameters()
    domain = DomainParameter()
    data = DataParameter()
    nn = NNParameter()
    physics = PhysicsParameter()
    assert p.domain.__dict__ == domain.__dict__
    assert p.data.__dict__ == data.__dict__
    assert p.nn.__dict__ == nn.__dict__
    assert p.physics.__dict__ == physics.__dict__

def test_equation_parameters():
    SSA = {}
    SSA["input"] = ["x", "y"]
    SSA["output"] = ["u", "v", "s", "H", "C"]
    SSA["output_lb"] = [-1.0e4/yts, -1.0e4/yts, -1.0e3,  10.0, 0.01]
    SSA["output_ub"] = [ 1.0e4/yts,  1.0e4/yts,  2.5e3, 2.0e3, 1.0e4]
    SSA["data_weights"] = [1.0e-8*yts**2.0, 1.0e-8*yts**2.0, 1.0e-6, 1.0e-6, 1.0e-8]
    p = EquationParameter(SSA)
    assert p.input == SSA["input"]
    assert p.output == SSA["output"]
    assert p.data_weights == SSA["data_weights"]

    p = SSAEquationParameter(SSA)
    assert p.scalar_variables['n'] == 3.0
    assert p.scalar_variables['B'] == 1.26802073401e+08

    SSA['scalar_variables'] = {'n':4.0}
    p = SSAEquationParameter(SSA)
    assert p.scalar_variables['n'] == 4.0
    assert p.scalar_variables['B'] == 1.26802073401e+08

    SSA["output_lb"] = [1.0e4/yts, -1.0e4/yts]
    with pytest.raises(Exception):
        p = EquationParameter(SSA)

    SSA["output_lb"] = [1.0e4/yts, -1.0e4/yts, -1.0e3,  10.0, 0.01]
    SSA["output_ub"] = [1.0e4/yts,  1.0e4/yts,  2.5e3, 2.0e3, 1.0e4]
    with pytest.raises(Exception):
        p = EquationParameter(SSA)

    SSA["output_lb"] = [-1.0e4/yts, -1.0e4/yts, -1.0e3,  10.0, 0.01]
    with pytest.raises(ValueError, match="output_ub"):
        p = EquationParameter(dict(SSA, output_ub=SSA["output_ub"][:2]))
    with pytest.raises(ValueError, match="data_weights"):
        p = EquationParameter(dict(SSA, data_weights=SSA["data_weights"][:2]))
    with pytest.raises(ValueError, match="pde_weights"):
        p = EquationParameter(dict(SSA, residuals=["f1", "f2"], pde_weights=[1.0]))
    with pytest.raises(ValueError, match="not a list"):
        p = EquationParameter(dict(SSA, residuals=["f1"], pde_weights=1.0))

    hp = {}
    hp['equations'] = {'SSA': {}}
    p = Parameters(hp)

    hp['equations'] = {'NOT DEFINED': {}}
    with pytest.raises(Exception):
        p = Parameters(hp)

def test_dummy_equation_parameters():
    DUMMY = {}
    DUMMY["input"] = ["x", "y"]
    DUMMY["output"] = ["u", "v", "s", "H", "C"]
    DUMMY["output_lb"] = [-1.0e4/yts, -1.0e4/yts, -1.0e3,  10.0, 0.01]
    DUMMY["output_ub"] = [ 1.0e4/yts,  1.0e4/yts,  2.5e3, 2.0e3, 1.0e4]

    p = DummyEquationParameter(DUMMY)
    assert p.input == DUMMY["input"]
    assert p.output == DUMMY["output"]
    assert p.data_weights == [1.0]*5

    DUMMY["data_weights"] = [1.0e-8*yts**2.0, 1.0e-8*yts**2.0, 1.0e-6, 1.0e-6, 1.0e-8]
    p = DummyEquationParameter(DUMMY)
    assert p.data_weights == DUMMY["data_weights"]

def test_training_parameters():
    hp =  {}
    hp['decay_steps'] = 10
    hp['decay_rate'] = 0.3
    p = TrainingParameter(hp)
    assert p.decay_steps == 10
    assert p.decay_rate == 0.3
    assert p.additional_loss == {}

    u_loss = {}
    u_loss['name'] = "vel log"
    u_loss['function'] = "VEL_LOG"
    u_loss['weight'] = 1.0
    hp['additional_loss'] = {"u": u_loss}
    p = TrainingParameter(hp)
    assert p.additional_loss["u"].name == u_loss['name']

    hp['random_seed'] = 1234
    p = TrainingParameter(hp)
    assert p.random_seed == 1234
    assert len(p.epochs) == 1
    assert len(p.optimizers) == 1

    hp['epochs'] = [10, 10]
    with pytest.raises(ValueError):
        p = TrainingParameter(hp)

    hp['optimizers'] = ['adam', 'L-BFGS']
    p = TrainingParameter(hp)
    assert len(p.epochs) == 2

    with pytest.raises(TypeError):
        hp['random_seed'] = 0.1
        p = TrainingParameter(hp)

    with pytest.raises(ValueError):
        hp['random_seed'] = 0
        p = TrainingParameter(hp)

    with pytest.raises(ValueError):
        hp['random_seed'] = 10000
        p = TrainingParameter(hp)

def test_training_callbacks():
    hp = {}
    p = TrainingParameter(hp)
    assert p.has_callbacks == False

def test_training_callbacks_EarlyStopping():
    hp = {}
    hp["min_delta"] = 1
    p = TrainingParameter(hp)
    assert p.has_EarlyStopping() == True
    assert p.patience == 0
    assert p.has_callbacks == True
    hp = {}
    hp["patience"] = 1
    p = TrainingParameter(hp)
    assert p.has_EarlyStopping() == True
    assert p.has_callbacks == True

def test_training_callbacks_Resampler():
    hp = {}
    hp["period"] = 1
    p = TrainingParameter(hp)
    assert p.has_callbacks == True
    assert p.has_PDEPointResampler() == True

def test_training_callbacks_Checkpoint():
    hp = {}
    hp["checkpoint"] = True
    p = TrainingParameter(hp)
    assert p.has_callbacks == True
    assert p.has_ModelCheckpoint() == True

def test_training_callbacks_MiniBatch():
    hp = {}
    hp["mini_batch"] = 100
    p = TrainingParameter(hp)
    if backend_name in ["pytorch", "paddle"]:
        assert p.has_callbacks == True
        assert p.has_MiniBatch() == True
    else:
        assert p.has_callbacks == False
        assert p.has_MiniBatch() == False

def test_print_parameters(capsys):
    hp = {}
    p = Parameters(hp)
    print(p) 
    captured = capsys.readouterr()
    assert "TrainingParameter" in captured.out
    assert "DomainParameter" in captured.out
    assert "DataParameter" in captured.out
    assert "NNParameter" in captured.out
    assert "PhysicsParameter" in captured.out

