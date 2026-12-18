from . import DataBase
from ..parameter import SingleDataParameter
from ..physics import Constants
from ..utils import plot_dict_data, load_mat, down_sample
import numpy as np


class MatData(DataBase, Constants):
    """ data loaded from a `.mat` file
    """
    _DATA_TYPE = "mat"
    def __init__(self, parameters=SingleDataParameter()):
        Constants.__init__(self)
        super().__init__(parameters)

    def get_ice_coordinates(self, mask_name=""):
        """ stack the coordinates `x` and `y`, assuming all the data in .mat 
            are in the ice covered region. This function is currently only 
            called by plotting to generate ice covered region.
        """
        # get the coordinates
        X_mask = np.hstack([self.X_dict[k].flatten()[:,None] for k in self.parameters.X_map if k in self.X_dict])

        return X_mask

    def load_data(self, domain=None, physics=None):
        """ load scatter data from a `.mat` file, return a dict with the required data
        """
        # Reading matlab data
        data = load_mat(self.parameters.data_path)

        # pre load x, y, then use domain.bbox to further get the inflag
        X = {}

        # load the coordinates
        for k, v in self.parameters.X_map.items():
            if v in data:
                X[k] = data[v]
            else:
                print(f"{v} is not found in the data from {self.parameters.data_path}, please specify the mapping in 'X_map'")

        # use the order in physics.input_var to determine x and y names
        if physics:
            xkeys = physics.input_var[0:2]
        else:
            xkeys = list(X.keys())

        # get the bbox from domain, set the rectangle, works for both static and time dependent domain
        if domain:
            bbox = domain.bbox()
            # set the flag based on the bbox region
            boxflag = (X[xkeys[0]]>=bbox[0][0]) & (X[xkeys[0]]<=bbox[1][0]) & (X[xkeys[1]]>=bbox[0][1]) & (X[xkeys[1]]<=bbox[1][1])
        else:
            boxflag = np.ones_like(X[xkeys[0]], dtype=bool)

        # load the coordinates
        for k in X.keys():
            self.X_dict[k] = X[k][boxflag].flatten()[:,None]

        # load all variables from parameters.name_map
        for k in self.parameters.name_map:
            if k in ['dir','dir_MC'] and isinstance(self.parameters.name_map[k],dict):
                for k1 in self.parameters.name_map[k]:
                    self.data_dict[k1] = (data[self.parameters.name_map[k][k1]][boxflag].flatten()[:,None])*self.parameters.scaling[k]
            else:
                self.data_dict[k] = (data[self.parameters.name_map[k]][boxflag].flatten()[:,None])*self.parameters.scaling[k]

        for k in self.parameters.name_map:
            if k in ['dir','dir_MC'] and isinstance(self.parameters.name_map[k],dict):
                # stack u_dir and v_dir into (2N,1) shape as the PointSetDirectionBC expects
                # stack coordinates accordingly into (2N,1) shape ([x1,x2,...xn,x1,x2,...xn],[y1,y2,...yn,y1,y2,...yn]) as PINNICLE expects
                self.X_dict[xkeys[0]] = np.vstack((self.X_dict[xkeys[0]], self.X_dict[xkeys[0]]))
                self.X_dict[xkeys[1]] = np.vstack((self.X_dict[xkeys[1]], self.X_dict[xkeys[1]]))
                self.data_dict[k] = np.vstack((self.data_dict['u_dir'],self.data_dict['v_dir']))
                self.data_dict.pop('u_dir')
                self.data_dict.pop('v_dir')

        if self.parameters.sample_only_inside:
            P = np.hstack((self.X_dict[xkeys[0]],self.X_dict[xkeys[1]]))
            inside = domain.inside_polygon(P)
            mask = np.where(inside!=0)
            for k in X.keys():
                self.X_dict[k] = self.X_dict[k][mask]
            for k,v in self.parameters.name_map.items():
                self.data_dict[k] = self.data_dict[k][mask]

    def plot(self, data_names=[], vranges={}, axs=None, **kwargs):
        """ TODO: scatter plot of the selected data from data_names
        """
        pass

    def prepare_training_data(self, data_size=None):
        """ prepare data for PINNs according to the settings in `data_size`
        """
        if data_size is None:
            data_size = self.parameters.data_size

        # initialize
        self.X = {}
        self.sol = {}

        # prepare x,y coordinates
        X_temp = self.get_ice_coordinates()

        # go through all keys in data_dict
        for k in self.data_dict:
            # if datasize has the key, then add to X and sol
            if k in data_size:
                if data_size[k] is not None:
                    # apply ice mask
                    sol_temp = self.data_dict[k].flatten()[:,None]
                    # random choose to a downscale sampling of the scatter data
                    if k in ['dir','dir_MC']:
                        idx = down_sample(X_temp[:int(X_temp.shape[0]/2),:], data_size[k])
                        idx = np.hstack((idx,idx+int(X_temp.shape[0]/2)))
                        self.X[k] = X_temp[idx, :]
                        self.sol[k] = sol_temp[idx, :]
                    else:
                        idx = down_sample(X_temp, data_size[k])
                        self.X[k] = X_temp[idx, :]
                        self.sol[k] = sol_temp[idx, :]
                else:
                    # if the size is None, then only use boundary conditions
                    raise ValueError(f"{k} can not be set to None in .mat data. \
                                     If {k} is not needed in training, please remove it from `data_size`")

