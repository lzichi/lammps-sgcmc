/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifndef LMP_MLIAP_UNIFIED_H
#define LMP_MLIAP_UNIFIED_H

#include "mliap_data.h"
#include "mliap_descriptor.h"
#include "mliap_model.h"

#include <Python.h>

#include <string>
#include <utility>
#include <vector>

namespace LAMMPS_NS {

class MLIAPDummyDescriptor : public MLIAPDescriptor, virtual protected Pointers {
 public:
  MLIAPDummyDescriptor(LAMMPS *);
  ~MLIAPDummyDescriptor() override;
  void compute_descriptors(class MLIAPData *) override;
  void compute_forces(class MLIAPData *) override;
  void compute_force_gradients(class MLIAPData *) override;
  void compute_descriptor_gradients(class MLIAPData *) override;
  void init() override;
  virtual void set_elements(char **, int);

  PyObject *unified_interface;    // MLIAPUnifiedInterface
  double rcutfac;
};

class MLIAPDummyModel : public MLIAPModel {
 public:
  MLIAPDummyModel(LAMMPS *, char * = nullptr);
  ~MLIAPDummyModel() override;
  int get_nparams() override;
  int get_gamma_nnz(class MLIAPData *) override;
  void compute_gradients(class MLIAPData *) override;
  void compute_gradgrads(class MLIAPData *) override;
  void compute_force_gradients(class MLIAPData *) override;
  double memory_usage() override;

  PyObject *unified_interface;

  // per-atom custom outputs declared by the Python model: (name, ncols), ncols = 0 for a vector
  std::vector<std::pair<std::string, int>> custom_outputs;
  void declare_custom_output(const std::string &name, int ncols)
  {
    custom_outputs.emplace_back(name, ncols);
  }

 protected:
  void read_coeffs(char *) override;
};

struct MLIAPBuildUnified_t {
  MLIAPData *data;
  MLIAPDummyDescriptor *descriptor;
  MLIAPDummyModel *model;
};

MLIAPBuildUnified_t build_unified(char *, MLIAPData *, LAMMPS *, char * = nullptr);
void update_pair_energy(MLIAPData *, double *);
void update_pair_forces(MLIAPData *, double *);
void mliap_set_custom_output(MLIAPData *, const std::string &, const double *, const long *, int);
bool mliap_custom_output_requested(MLIAPData *, const std::string &);

}    // namespace LAMMPS_NS

#endif
