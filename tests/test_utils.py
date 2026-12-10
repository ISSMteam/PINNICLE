import pytest
import pinnicle
import os
import numpy as np
import deepxde as dde
import deepxde.backend as bkd
from deepxde.backend import backend_name, jax
from pinnicle.utils import *

if backend_name == "jax":
    jax.config.update("jax_enable_x64", True) # force jax to use float64

data = {"s":1, "v":[1, 2, 3]}

def test_save_and_load_dict(tmp_path):
    save_dict_to_json(data, tmp_path, "temp.json")
    save_dict_to_json(data, tmp_path, "noextension")
    assert data == load_dict_from_json(tmp_path, "temp.json")
    assert data == load_dict_from_json(tmp_path, "temp")
    assert data == load_dict_from_json(tmp_path, "noextension.json")
    with pytest.raises(Exception):
        load_dict_from_json(tmp_path, "notexist")

def test_save_dict_with_numpy_and_tensor_values(tmp_path):
    np_data = {"f32": np.float32(1.5), "i64": np.int64(3), "arr": np.array([1.0, 2.0], dtype=np.float32),
               "mat": np.ones((2, 2)), "nested": {"lb": np.float32(-2.0)}, "list": [np.float64(0.5), 1],
               "tensor": bkd.as_tensor(np.array([1.0, 2.0]))}
    save_dict_to_json(np_data, tmp_path, "np.json")
    assert load_dict_from_json(tmp_path, "np.json") == {"f32": 1.5, "i64": 3, "arr": [1.0, 2.0],
            "mat": [[1.0, 1.0], [1.0, 1.0]], "nested": {"lb": -2.0}, "list": [0.5, 1], "tensor": [1.0, 2.0]}
    with pytest.raises(TypeError):
        save_dict_to_json({"obj": object()}, tmp_path, "bad.json")

def test_data_misfit():
    with pytest.raises(Exception):
        data_misfit.get("not defined")
    dde_loss = ["mean absolute error", "MAE", "mae", "mean squared error", "mse", "mean l2 relative error", "softmax cross entropy", "zero"]
    for l in dde_loss:
        assert data_misfit.get(l) == l

def test_data_misfit_functions():
    assert data_misfit.get("VEL_LOG") != None
    assert data_misfit.get("MEAN_SQUARE_LOG") != None
    assert data_misfit.get("MAPE") != None
    assert data_misfit.get("VEL_LOG")(bkd.as_tensor([1.0]),bkd.as_tensor([1.0])) == 0.0
    assert data_misfit.get("MEAN_SQUARE_LOG")(bkd.as_tensor([1.0]),bkd.as_tensor([1.0])) == 0.0
    assert data_misfit.get("MAPE")(bkd.as_tensor([1.0]),bkd.as_tensor([1.0])) == 0.0

@pytest.mark.parametrize("name, y_true, y_pred, expected", [
    ("VEL_LOG", [1.0, -1.0], [np.e, -np.e], 1.0),       # mean(log(|pred|/|true|)^2)
    ("MEAN_SQUARE_LOG", [0.0, 0.0], [np.e-1.0, 0.0], 0.5),  # mean((log(1+true)-log(1+pred))^2)
    ("MAPE", [2.0, 4.0], [1.0, 4.0], 25.0),              # mean(|(true-pred)/true|)*100
])
def test_data_misfit_function_values(name, y_true, y_pred, expected):
    loss = data_misfit.get(name)(bkd.as_tensor(np.array(y_true)), bkd.as_tensor(np.array(y_pred)))
    assert np.isclose(float(bkd.to_numpy(loss)), expected)

def test_data_misfit_get_list_and_callable():
    def my_loss(y_true, y_pred):
        return 0.0
    assert data_misfit.get(my_loss) is my_loss
    assert data_misfit.get(["MSE", "MAPE", my_loss]) == ["MSE", data_misfit.get("MAPE"), my_loss]
    assert data_misfit.get(("MAE",)) == ["MAE"]
    with pytest.raises(ValueError):
        data_misfit.get(["MSE", 1])

def test_loadmat():
    filename = "flightTracks.mat"
    repoPath = os.path.dirname(__file__) + "/../examples/"
    appDataPath = os.path.join(repoPath, "dataset")
    path = os.path.join(appDataPath, filename)
    assert load_mat(path)

    filename = "flightTracks73.mat"
    repoPath = os.path.dirname(__file__) + "/../examples/"
    appDataPath = os.path.join(repoPath, "dataset")
    path = os.path.join(appDataPath, filename)
    assert load_mat(path)

def test_down_sample_core():
    filename = "flightTracks.mat"
    repoPath = os.path.dirname(__file__) + "/../examples/"
    appDataPath = os.path.join(repoPath, "dataset")
    path = os.path.join(appDataPath, filename)
    data = load_mat(path)
    points = np.hstack((data['x'].flatten()[:,None],
                        data['y'].flatten()[:,None]))

    ind = down_sample_core(points)
    assert ind.shape == (2966,)

def test_down_sample():
    filename = "flightTracks.mat"
    repoPath = os.path.dirname(__file__) + "/../examples/"
    appDataPath = os.path.join(repoPath, "dataset")
    path = os.path.join(appDataPath, filename)
    data = load_mat(path)
    points = np.hstack((data['x'].flatten()[:,None],
                        data['y'].flatten()[:,None]))

    sizeList = [100,200,500,2000]
    for size in sizeList:
        ind = down_sample(points, size)
        assert ind.shape == (size,)

    ind = down_sample(points, 4000)
    assert ind.shape == (3129,)
    ind = down_sample(points, "MAX")
    assert ind.shape == (3129,)

def test_slice_column():
    a = np.array([[1,2],[3,4]])
    c = pinnicle.utils.backends_specified.slice_column_tf(a, 1)
    assert c.shape == (2, 1)
    assert c[1] == 4
    c = pinnicle.utils.backends_specified.slice_column_jax(a, 1)
    assert c.shape == (1,)
    assert c[0] == 2

def test_ppow():
    a = bkd.as_tensor([2.0])
    c = pinnicle.utils.backends_specified.ppow(a, 2.0)
    assert c == 4.0

def test_interpfrombedmachine():
    x = np.array([300025,301025,302025])
    y = np.array([-2579975, -2578975, -2577975])
    repoPath = os.path.dirname(__file__) + "/../examples/"
    appDataPath = os.path.join(repoPath, "dataset")
    path = os.path.join(appDataPath, "subdomain_bed.nc")
    var_interp = interpfrombedmachine(x, y, "thickness", path)
    assert var_interp.shape == (3,)

def test_createsubdomain():
    xmin = 300000
    ymin = -2580000
    xid = 1
    yid = 1
    dx = 50000
    dy = 50000
    x0, x1, y0, y1 = createsubdomain(xmin, ymin, xid, yid, dx, dy)
    assert x1 == 400000
    assert y1 == -2480000
    assert x0 == 350000
    assert y0 == -2530000
    x0, x1, y0, y1 = createsubdomain(xmin, ymin, xid, yid, dx, dy, 0.1)
    assert x1 == 405000
    assert y1 == -2475000
    assert x0 == 345000
    assert y0 == -2535000
    with pytest.raises(Exception):
        createsubdomain(xmin, ymin, xid, yid, dx, dy, 1.1)
    with pytest.raises(Exception):
        createsubdomain(xmin, ymin, xid, yid, dx, dy, -0.1)

def test_subdomainmask():
    xmin = 300000
    ymin = -2580000
    xmax = 400000
    ymax = -2480000
    subdomain = (xmin, xmax, ymin,ymax)
    repoPath = os.path.dirname(__file__) + "/../examples/"
    appDataPath = os.path.join(repoPath, "dataset")
    path = os.path.join(appDataPath, "subdomain_bed.nc")
    assert subdomainmask(subdomain, path) == True
    assert subdomainmask((400,300,400,300), path) == False

def test_find_subdomains_with_mask():
    xmin = 300000
    ymin = -2580000
    dx = 100000
    repoPath = os.path.dirname(__file__) + "/../examples/"
    appDataPath = os.path.join(repoPath, "dataset")
    path = os.path.join(appDataPath, "subdomain_bed.nc")
    Nlist, Nx, Ny = find_subdomains_with_mask(path, xmin, ymin, 1000000, 400000, dx, dx)
    assert len(Nlist) == 1
    assert Nlist[0] == (0,0)
    assert Nx == 10
    assert Ny == 4

def test_rect_weights():
    X, Y = np.meshgrid(np.linspace(-1, 2, 5), np.linspace(-1, 2, 5))
    W = feathered_rect_weights(X.flatten(), Y.flatten(), rect=(0, 1, 0, 1), width=0.5)
    assert W[1] == 0.0
    assert W[12] == 1.0
    assert W[13] == 0.5
    assert W[24] == 0.0
    
def test_default_float_type():
    assert default_float_type() is not None
    assert default_float_type() in bkd.data_type_dict.values()
    assert default_float_type() == bkd.data_type_dict['float64']

def test_coord_window_indices():
    co = np.linspace(0,100,10)
    i0, i1 = coord_window_indices(co,3,50)
    assert i0 == 1 and i1 == 5
    i0, i1 = coord_window_indices(co[::-1],50,3)
    assert i0 == 5 and i1 == 9

