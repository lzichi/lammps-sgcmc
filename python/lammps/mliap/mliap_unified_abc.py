from abc import ABC, abstractmethod
import pickle

class MLIAPUnified(ABC):
    """Abstract base class for MLIAPUnified."""

    def __init__(self, interface = None, element_types = None,
                 ndescriptors = None, nparams = None, rcutfac = None,
                 custom_outputs = None):
        self.interface = interface
        self.element_types = element_types
        self.ndescriptors = ndescriptors
        self.nparams = nparams
        self.rcutfac = rcutfac
        # Per-atom custom outputs for fix pair, {name: ncols}; ncols = 0 for a
        # per-atom vector, ncols > 0 for a per-atom array, "natoms" or
        # "<k>*natoms" for k columns per atom in the system. Publish them in
        # compute_forces() with data.set_custom_output(name, values) and skip
        # the work when data.custom_output_requested(name) is False.
        self.custom_outputs = {} if custom_outputs is None else dict(custom_outputs)

    @abstractmethod
    def compute_gradients(self, data):
        """Compute gradients."""

    @abstractmethod
    def compute_descriptors(self, data):
        """Compute descriptors."""

    @abstractmethod
    def compute_forces(self, data):
        """Compute forces."""

    def pickle(self, fname):
        with open(fname, 'wb') as fp:
            pickle.dump(self, fp)
