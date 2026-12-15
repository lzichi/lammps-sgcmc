.. index:: pair_style mliap
.. index:: pair_style mliap/kk

pair_style mliap command
========================

Accelerator Variants: *mliap/kk*

Syntax
""""""

.. code-block:: LAMMPS

   pair_style mliap ... keyword values ...

* one or two keyword/value pairs must be appended
* keyword = *model* or *descriptor* or *unified*

  .. parsed-literal::

       *model* values = style filename
         style = *linear* or *quadratic* or *nn* or *mliappy*
         filename = name of file containing model definitions
       *descriptor* values = style filename
         style = *sna* or *so3* or *ace*
         filename = name of file containing descriptor definitions
       *unified* values = filename ghostneigh_flag
         filename = name of file containing serialized unified Python object
         ghostneigh_flag = 0/1 to turn off/on inclusion of ghost neighbors in neighbors list

Examples
""""""""

.. code-block:: LAMMPS

   pair_style mliap model linear InP.mliap.model descriptor sna InP.mliap.descriptor
   pair_style mliap model quadratic W.mliap.model descriptor sna W.mliap.descriptor
   pair_style mliap model nn Si.nn.mliap.model descriptor so3 Si.nn.mliap.descriptor
   pair_style mliap model mliappy ACE_NN_Pytorch.pt descriptor ace ccs_single_element.yace
   pair_style mliap unified mliap_unified_lj_Ar.pkl 0
   pair_coeff * * In P

Description
"""""""""""

Pair style *mliap* provides a general interface to families of
machine-learning interatomic potentials.  It allows separate definitions
of the interatomic potential functional form (*model*) and the geometric
quantities that characterize the atomic positions (*descriptor*).

By defining *model* and *descriptor* separately, it is possible to use
many different models with a given descriptor, or many different
descriptors with a given model.  The pair style currently supports *sna*,
*so3* and *ace* descriptor styles, but it is straightforward to add new
descriptor styles.  By using the *unified* keyword, it is possible to
define a Python model that combines functionalities of both *model* and
*descriptor*.

The SNAP descriptor style *sna* is the same as that used by
:doc:`pair_style snap <pair_snap>`, including the linear, quadratic, and
chem variants.  The available models are *linear*, *quadratic*, *nn*,
and *mliappy*.  The *mliappy* style can be used to couple python models,
e.g. PyTorch neural network energy models, and requires building LAMMPS
with the PYTHON package (see below).  In order to train a model, it is
useful to know the gradient or derivative of energy, force, and stress
w.r.t. model parameters. This information can be accessed using the
related :doc:`compute mliap <compute_mliap>` command.

.. versionadded:: 2Jun2022

The descriptor style *so3* is a descriptor that is derived from the
the smooth SO(3) power spectrum with the explicit inclusion of a radial
basis :ref:`(Bartok) <Bartok2013>` and :ref:`(Zagaceta) <Zagaceta2020>`.
The available models are *linear* and *nn*.

.. versionadded:: 17Apr2024

The descriptor style *ace* is a class of highly general atomic
descriptors, atomic cluster expansion descriptors (ACE) from
:ref:`(Drautz19) <Drautz19>`, that include a radial basis, an angular
basis, and bases for other variables (such as chemical species) if
relevant. In descriptor style *ace*, the *ace* descriptors may be
defined up to an arbitrary body order. This descriptor style is the same
as that used in :doc:`pair_style pace <pair_pace>` and :doc:`compute
pace <compute_pace>`.  The available models with *ace* in ML-IAP are
*linear* and *mliappy*.  The *ace* descriptors and models require
building LAMMPS with the ML-PACE package (see below).  The *mliappy*
model style may be used with *ace* descriptors, but it requires that
LAMMPS is also built with the PYTHON package.  As with other model
styles, the *mliappy* model style can be used to couple arbitrary python
models that use the *ace* descriptors such as Pytorch NNs.  Note that
*ALL* mliap model styles with *ace* descriptors require that descriptors
and hyperparameters are supplied in a `.yace` or `.ace` file, similar to
:doc:`compute pace <compute_pace>`.

The pair_style *mliap* command must be followed by two keywords *model*
and *descriptor* in either order, or the one keyword *unified*.  A
single *pair_coeff* command is also required.  The first 2 arguments
must be \* \* so as to span all LAMMPS atom types.  This is followed by
a list of N arguments that specify the mapping of MLIAP element names to
LAMMPS atom types, where N is the number of LAMMPS atom types.

The *model* keyword is followed by the model style. This is followed by
a single argument specifying the model filename containing the
parameters for a set of elements.  The model filename usually ends in
the *.mliap.model* extension.  It may contain parameters for many
elements. The only requirement is that it contain at least those element
names appearing in the *pair_coeff* command.

The top of the model file can contain any number of blank and comment
lines (start with #), but follows a strict format after that. The first
non-blank non-comment line must contain two integers:

* nelems  = Number of elements
* nparams = Number of parameters

When the *model* keyword is *linear* or *quadratic*, this is followed by
one block for each of the *nelem* elements.  Each block consists of
*nparams* parameters, one per line.  Note that this format is similar,
but not identical to that used for the :doc:`pair_style snap
<pair_snap>` coefficient file.  Specifically, the line containing the
element weight and radius is omitted, since these are handled by the
*descriptor*.

When the *model* keyword is *nn* (neural networks), the model file can
contain blank and comment lines (start with #) anywhere. The second
non-blank non-comment line must contain the string NET, followed by two
integers:

* ndescriptors = Number of descriptors
* nlayers      = Number of layers (including the hidden layers and the output layer)

and followed by a sequence of a string and an integer for each layer:

* Activation function (linear, sigmoid, tanh or relu)
* nnodes = Number of nodes

This is followed by one block for each of the *nelem* elements. Each
block consists of *scale0* minimum value, *scale1* (maximum - minimum)
value, in order to normalize the descriptors, followed by *nparams*
parameters, including *bias* and *weights* of the model, starting with
the first node of the first layer and so on, with a maximum of 30 values
per line.

The detail of *nn* module implementation can be found at :ref:`(Yanxon) <Yanxon2020>`.

.. admonition:: Notes on mliappy models
   :class: note

   When the *model* keyword is *mliappy*, if the filename ends in '.pt',
   or '.pth', it will be loaded using pytorch; otherwise, it will be
   loaded as a pickle file.  To load a model from memory (i.e. an
   existing python object), specify the filename as "LATER", and then
   call `lammps.mliap.load_model(model)` from python before using the
   pair style.  When using LAMMPS via the library mode, you will need to
   call `lammps.mliappy.activate_mliappy(lmp)` on the active LAMMPS
   object before the pair style is defined.  This call locates and loads
   the mliap-specific python module that is built into LAMMPS.

The *descriptor* keyword is followed by a descriptor style, and additional arguments.
Currently three descriptor styles are available: *sna*, *so3*, and *ace*.

- *sna* indicates the bispectrum component descriptors used by the Spectral
  Neighbor Analysis Potential (SNAP) potentials of :doc:`pair_style snap
  <pair_snap>`.  A single additional argument specifies the descriptor
  filename containing the parameters and setting used by the SNAP
  descriptor.  The descriptor filename usually ends in the
  *.mliap.descriptor* extension.

- *so3* indicated the power spectrum component descriptors. A single additional
  argument specifies the descriptor filename containing the parameters and setting.

- *ace* indicates the atomic cluster expansion (ACE) descriptors. A single
  additional argument specifies the filename containing parameters, settings, and
  definitions of the ace descriptors (through tabulated basis function indices and
  corresponding generalized Clebsch-Gordan coefficients) in the ctilde file format,
  e.g. in the potential file format with `*.ace` or `*.yace` extensions from
  :doc:`pair_style pace <pair_pace>`. Note that unlike the potential file, the
  Clebsch-Gordan coefficients in the descriptor file supplied should *NOT* be
  multiplied by linear or square root embedding terms.


The SNAP descriptor file closely follows the format of the
:doc:`pair_style snap <pair_snap>` parameter file.  The file can contain
blank and comment lines (start with #) anywhere. Each non-blank
non-comment line must contain one keyword/value pair. The required
keywords are *rcutfac* and *twojmax*\ . There are many optional keywords
that are described on the :doc:`pair_style snap <pair_snap>` doc page.
In addition, the SNAP descriptor file must contain the *nelems*,
*elems*, *radelems*, and *welems* keywords.  The *nelems* keyword
specifies the number of elements provided in the other three keywords.
The *elems* keyword is followed by a list of *nelems* element names that
must include the element names appearing in the *pair_coeff* command,
but can contain other names too.  Similarly, the *radelems* and *welems*
keywords are followed by lists of *nelems* numbers giving the element
radius and element weight of each element. Obviously, the order in which
the elements are listed must be consistent for all three keywords.

The SO3 descriptor file is similar to the SNAP descriptor except that it
contains a few more arguments (e.g., *nmax* and *alpha*). The preparation
of SO3 descriptor and model files can be done with the
`PyXtal_FF <https://github.com/MaterSim/PyXtal_FF>`_ package.

The ACE descriptor file differs from the SNAP and SO3 files. It more
closely resembles the potential file format for linear or square-root
embedding ACE potentials used in the :doc:`pair_style pace <pair_pace>`.
As noted above, the key difference is that the Clebsch-Gordan
coefficients in the descriptor file with *mliap descriptor ace* are
*NOT* multiplied by linear or square root embedding terms.  In other
words,the model is separated from the descriptor definitions and
hyperparameters.  In :doc:`pair_style pace <pair_pace>`, they are
combined.  The ACE descriptor files required by *mliap* are generated
automatically in `FitSNAP <https://github.com/FitSNAP/FitSNAP>`_ during
linear, pytorch, etc. ACE model fitting. Additional tools are provided
there to prepare *ace* descriptor files and hyperparameters before model
fitting.  The *ace* descriptor files can also be extracted from ACE
model fits in `python-ace. <https://github.com/ICAMS/python-ace>`_.  It
is important to note that order of the types listed in :doc:`pair_coeff
<pair_coeff>` must match the order of the elements/types listed in the
ACE descriptor file for all *mliap* styles when using *ace* descriptors.

See the :doc:`pair_coeff <pair_coeff>` page for alternate ways
to specify the path for these *model* and *descriptor* files.

.. note::

   To significantly reduce SO3 descriptor/force calculation time,
   some properties are pre-computed and reused during the calculation.
   These can consume a significant amount of RAM for simulations of
   larger systems since their size depends on the total number of
   neighbors per MPI process.

.. versionadded:: 3Nov2022

The *unified* keyword is followed by an argument specifying the
filename containing the serialized unified Python object and the "ghostneigh" toggle
(0/1) to disable/enable the construction of neighbors lists including
neighbors of ghost atoms. If the filename ends in '.pt', or '.pth', it will be loaded
using pytorch; otherwise, it will be loaded as a pickle file.
If ghostneigh is enabled, it is recommended to set :doc:`comm_modify <comm_modify>`
cutoff manually, such as in the following example.


.. code-block:: LAMMPS

   variable ninteractions equal 2
   variable cutdist equal 7.5
   variable skin equal 1.0
   variable commcut equal (${ninteractions}*${cutdist})+${skin}
   neighbor ${skin} bin
   comm_modify cutoff ${commcut}


.. note::

  To load a model from memory
  (i.e. an existing python object), call `lammps.mliap.load_unified(unified)`
  from python, and then specify the filename as "EXISTS". When using LAMMPS via
  the library mode, you will need to call `lammps.mliappy.activate_mliappy(lmp)`
  on the active LAMMPS object before the pair style is defined. This call locates
  and loads the mliap-specific python module that is built into LAMMPS.

Per-atom custom outputs from unified Python models
--------------------------------------------------

.. versionadded:: TBD

A unified Python model can compute per-atom quantities besides energies
and forces, and pass them to :doc:`fix pair <fix_pair>`. This takes three
steps.

1. **Declare** the outputs in the model's ``custom_outputs`` attribute, a
   dictionary from name to number of columns. Use ``0`` for a per-atom
   vector and ``n > 0`` for a per-atom array with ``n`` columns. Use
   ``"natoms"`` or ``"k*natoms"`` for ``k`` columns per atom in the system,
   for example a pairwise quantity with one column per atom ID. LAMMPS
   reads the declarations when the model is loaded by ``pair_style``, so
   ``fix pair`` knows the size of each output before the first step.

2. **Check** in ``compute_forces(data)`` whether an output is needed:
   ``data.custom_output_requested(name)`` is true when a ``fix pair``
   reads that output after this force evaluation. If ``fix pair`` uses a
   trigger flag (final ``1`` in its field list), it is true only on that
   fix's output steps; without a trigger flag, it is true on every step.
   Outputs that no ``fix pair`` reads are never requested, so an expensive
   output costs nothing unless it is used.

3. **Publish** the values with ``data.set_custom_output(name, values)``:
   shape ``(data.nlocal,)`` for a vector, ``(data.nlocal, n)`` for an
   array, in LAMMPS local atom order. ``values`` may be a numpy, cupy or
   torch array, on the CPU or GPU; it is copied as ``float64``. Undeclared
   names and wrong shapes raise a Python ``ValueError``.

``data.tag`` holds the atom IDs of the local and ghost atoms, shape
``(data.ntotal,)``. Ghost atoms carry the ID of the atom they are an
image of. Use it to identify the partner atoms of pairwise quantities.

For example, a unified Lennard-Jones model can publish its per-atom
energy, and a two-column array with each atom's ID and neighbor count:

.. code-block:: python

   class OutputLJ(MLIAPUnifiedLJ):
       def __init__(self, *args, **kwargs):
           super().__init__(*args, **kwargs)
           self.custom_outputs = {"lj_energy": 0, "lj_tag": 2}

       def compute_forces(self, data):
           ...
           if data.custom_output_requested("lj_energy"):
               energy = np.bincount(data.pair_i, weights=0.5 * eij,
                                    minlength=data.nlocal)[:data.nlocal]
               data.set_custom_output("lj_energy", energy)
           if data.custom_output_requested("lj_tag"):
               nneigh = np.bincount(data.pair_i, minlength=data.nlocal)[:data.nlocal]
               data.set_custom_output("lj_tag", np.stack([data.tag[:data.nlocal], nneigh], axis=1))

The corresponding LAMMPS commands read every step's energies, and the
array only every 5 steps:

.. code-block:: LAMMPS

   fix energy all pair 1 mliap lj_energy 0
   fix tags all pair 5 mliap lj_tag 1
   dump atoms all custom 5 atoms.dump id f_energy f_tags[1] f_tags[2]

See ``examples/mliap/in.mliap.unified.lj.outputs`` for a complete
input. Its model publishes per-atom energies and forces as custom
outputs, and the input compares them with :doc:`compute pe/atom
<compute_pe_atom>` and the forces computed by LAMMPS. Run it with the
KOKKOS package on a GPU using
``lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.mliap.unified.lj.outputs``.

----------

.. include:: accel_styles.rst

----------

Mixing, shift, table, tail correction, restart, rRESPA info
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

For atom type pairs I,J and I != J, where types I and J correspond to
two different element types, mixing is performed by LAMMPS with
user-specifiable parameters as described above.  You never need to
specify a pair_coeff command with I != J arguments for this style.

This pair style does not support the :doc:`pair_modify <pair_modify>`
shift, table, and tail options.

This pair style does not write its information to :doc:`binary restart
files <restart>`, since it is stored in potential files.  Thus, you need
to re-specify the pair_style and pair_coeff commands in an input script
that reads a restart file.

This pair style can only be used via the *pair* keyword of the
:doc:`run_style respa <run_style>` command.  It does not support the
*inner*, *middle*, *outer* keywords.

----------

Restrictions
""""""""""""

This pair style is part of the ML-IAP package.  It is only enabled if
LAMMPS was built with that package. In addition, building LAMMPS with
the ML-IAP package requires building LAMMPS with the ML-SNAP package.
The *mliappy* model requires building LAMMPS with the PYTHON package.
The *ace* descriptor requires building LAMMPS with the ML-PACE package.
See the :doc:`Build package <Build_package>` page for more info. Note
that `pair_mliap/kk` acceleration will *not* invoke the `kk`
accelerated variants of SNAP or ACE descriptors.


Related commands
""""""""""""""""

:doc:`pair_style snap  <pair_snap>`, :doc:`compute mliap <compute_mliap>`

Default
"""""""

none

----------

.. _Bartok2013:

**(Bartok2013)** Bartok, Kondor, Csanyi, Phys Rev B, 87, 184115 (2013).

.. _Zagaceta2020:

**(Zagaceta2020)** Zagaceta, Yanxon, Zhu, J Appl Phys, 128, 045113 (2020).

.. _Yanxon2020:

**(Yanxon2020)** Yanxon, Zagaceta, Tang, Matteson, Zhu, Mach. Learn.: Sci. Technol. 2, 027001 (2020).
