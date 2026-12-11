import deepxde as dde
import deepxde.backend as bkd
from deepxde.backend import backend_name, tf, jax, torch, paddle
import numbers

# ---- tensorflow {{{
def surface_log_vel_misfit_tf(v_true, v_pred):
    """Compute SurfaceLogVelMisfit: This function is for tensorflow backend
    """
    epsvel=2.220446049250313e-16
    return bkd.reduce_mean(bkd.square((tf.math.log((tf.abs(v_pred)+epsvel)/(tf.abs(v_true)+epsvel)))))

def mean_squared_log_error_tf(y_true, y_pred):
    """ use tensorflow function to compute mean squared log error
    """
    return tf.keras.losses.MeanSquaredLogarithmicError()(y_true, y_pred)
#}}}
# ---- jax {{{
def surface_log_vel_misfit_jax(v_true, v_pred):
    """Compute SurfaceLogVelMisfit: This function is for jax
    """
    epsvel=2.220446049250313e-16
    return bkd.reduce_mean(bkd.square((jax.numpy.log((jax.numpy.abs(v_pred)+epsvel)/(jax.numpy.abs(v_true)+epsvel)))))

def mean_squared_log_error_jax(y_true, y_pred):
    """ use jax/numpy function to compute mean squared log error
    """
    return bkd.reduce_mean(bkd.square(jax.numpy.log(y_true+1.0) - jax.numpy.log(y_pred+1.0)))
#}}}
# ---- pytorch {{{
def surface_log_vel_misfit_pytorch(v_true, v_pred):
    """Compute SurfaceLogVelMisfit: This function is for pytorch backend
    """
    epsvel=2.220446049250313e-16
    return bkd.reduce_mean(bkd.square((torch.log((bkd.abs(v_pred)+epsvel)/(bkd.abs(v_true)+epsvel)))))

def mean_squared_log_error_pytorch(y_true, y_pred):
    """ use log function to compute mean squared log error
    """
    return bkd.reduce_mean(bkd.square(torch.log(y_true+1.0) - torch.log(y_pred+1.0)))
#}}}
# ---- paddle {{{
def surface_log_vel_misfit_paddle(v_true, v_pred):
    """Compute SurfaceLogVelMisfit: This function is for paddle backend
    """
    epsvel=2.220446049250313e-16
    return bkd.reduce_mean(bkd.square((paddle.log((bkd.abs(v_pred)+epsvel)/(bkd.abs(v_true)+epsvel)))))

def mean_squared_log_error_paddle(y_true, y_pred):
    """ use log function to compute mean squared log error
    """
    return bkd.reduce_mean(bkd.square(paddle.log(y_true+1.0) - paddle.log(y_pred+1.0)))
#}}}
def mean_absolute_percentage_error(y_true, y_pred):
    """Calculates the Mean Absolute Percentage Error (MAPE).
    """
    # Ensure y_true is not zero to avoid division by zero
    # Add a small epsilon to the denominator to prevent NaN values
    epsvel=2.220446049250313e-16
    return bkd.reduce_mean(bkd.abs((y_true - y_pred) / (y_true + epsvel))) * 100
# ---------------
def loss_dict_tf():
    return {
            "VEL_LOG": surface_log_vel_misfit_tf,
            "MEAN_SQUARE_LOG": mean_squared_log_error_tf,
            "MAPE":mean_absolute_percentage_error,
            }

def loss_dict_jax():
    return {
            "VEL_LOG": surface_log_vel_misfit_jax,
            "MEAN_SQUARE_LOG": mean_squared_log_error_jax,
            "MAPE":mean_absolute_percentage_error,
            }

def loss_dict_pytorch():
    return {
            "VEL_LOG": surface_log_vel_misfit_pytorch,
            "MEAN_SQUARE_LOG": mean_squared_log_error_pytorch,
            "MAPE":mean_absolute_percentage_error,
            }

def loss_dict_paddle():
    return {
            "VEL_LOG": surface_log_vel_misfit_paddle,
            "MEAN_SQUARE_LOG": mean_squared_log_error_paddle,
            "MAPE":mean_absolute_percentage_error,
            }

if backend_name ==  "tensorflow":
    LOSS_DICT = loss_dict_tf()
elif backend_name == "jax":
    LOSS_DICT = loss_dict_jax()
elif backend_name == "pytorch":
    LOSS_DICT = loss_dict_pytorch()
elif backend_name == "paddle":
    LOSS_DICT = loss_dict_paddle()

def get(identifier):
    """Retrieves a loss function.

    Args:
        identifier: A loss identifier. String name of a loss function, or a loss function.

    Returns:
        A loss function.
    """
    if isinstance(identifier, (list, tuple)):
        return list(map(get, identifier))
    if isinstance(identifier, str):
        if identifier in RAW_LOSS_DICT:
            return RAW_LOSS_DICT[identifier]
        elif identifier in LOSS_DICT:
            return LOSS_DICT[identifier]
        elif identifier in dde.losses.LOSS_DICT:
            return identifier
    if callable(identifier):
        return identifier

    raise ValueError("Could not interpret loss function identifier:", identifier)



# ---- custom losses registered from a run script ----

# Losses registered here (needs_true_values=True) receive the observed data as
# `y_true` and the raw network output as `y_pred`, instead of the DeepXDE
# convention (y_true = 0, y_pred = misfit).
RAW_LOSS_DICT = {}


def register(name, needs_true_values=False):
    """Register a custom loss function under `name`, so that it can be used in
    the hyperparameter dict (e.g. `training.loss_functions` or
    `training.additional_loss[...].function`) and therefore be saved to and
    reloaded from params.json.

    Set `needs_true_values=True` if the loss expects the observed data as
    `y_true` and the raw network output (or operator output) as `y_pred`.
    By default the loss follows the DeepXDE convention, where `y_true` is a
    zero tensor and `y_pred` is the precomputed misfit.

    Must be called before `PINN(params)` is constructed, since the loss names
    are resolved when the parameters are checked.
    """
    def decorator(function):
        if needs_true_values:
            RAW_LOSS_DICT[name] = function
        else:
            LOSS_DICT[name] = function
        return function
    return decorator


def raw_output(function):
    """Mark a callable loss so that it receives (observed data, raw prediction)
    instead of (zeros, misfit). Note: unlike `register`, a callable passed
    directly in the hyperparameter dict cannot be saved to params.json.
    """
    function._needs_true_values = True
    return function


def is_raw_output_loss(identifier):
    """True if `identifier` refers to a loss that expects (values, prediction)."""
    if isinstance(identifier, str):
        return identifier in RAW_LOSS_DICT
    return getattr(identifier, "_needs_true_values", False)


def current_values(bc):
    """Observed data of a PointSet BC, respecting the current mini-batch."""
    if getattr(bc, "batch_size", None) is not None:
        return bc.values[bc.batch_indices]
    return bc.values


class RawOutputPointSetBC(dde.icbc.PointSetBC):
    """Like ``dde.icbc.PointSetBC``, but ``error()`` returns the raw network
    output instead of the misfit, so that a loss registered with
    ``needs_true_values=True`` can compute its own misfit from the observed
    data and the prediction.
    """

    def error(self, X, inputs, outputs, beg, end, aux_var=None):
        if isinstance(self.component, numbers.Number):
            return outputs[beg:end, self.component : self.component + 1]
        return outputs[beg:end, self.component]


class RawOutputPointSetOperatorBC(dde.icbc.PointSetOperatorBC):
    """Like ``dde.icbc.PointSetOperatorBC``, but ``error()`` returns the
    operator output ``func(inputs, outputs, X)`` instead of the operator output
    minus the target values.
    """

    def error(self, X, inputs, outputs, beg, end, aux_var=None):
        return self.func(inputs, outputs, X)[beg:end]


def to_raw_output_bc(bc):
    """Convert a PointSet BC in place to its raw-output variant.

    The raw-output classes only override ``error()``, so the class is swapped
    without touching the stored points, values, component, or batch sampler.
    """
    if isinstance(bc, (RawOutputPointSetBC, RawOutputPointSetOperatorBC)):
        return bc
    if isinstance(bc, dde.icbc.PointSetOperatorBC):
        bc.__class__ = RawOutputPointSetOperatorBC
    elif isinstance(bc, dde.icbc.PointSetBC):
        bc.__class__ = RawOutputPointSetBC
    else:
        raise ValueError(f"Cannot convert {type(bc).__name__} to a raw-output BC")
    return bc


def make_raw_output_loss(bc, function):
    """Wrap `function` so that DeepXDE's internal call
    ``loss_fn(zeros_like(error), error)`` becomes
    ``function(observed_values, prediction)``.
    """
    def loss(y_true, y_pred):
        return function(current_values(bc), y_pred)
    return loss
