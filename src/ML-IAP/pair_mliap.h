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

#ifdef PAIR_CLASS
// clang-format off
PairStyle(mliap,PairMLIAP);
// clang-format on
#else

#ifndef LMP_PAIR_MLIAP_H
#define LMP_PAIR_MLIAP_H

#include "pair.h"

#include <map>
#include <string>
#include <vector>

namespace LAMMPS_NS {

class PairMLIAP : public Pair {
 public:
  PairMLIAP(class LAMMPS *);
  ~PairMLIAP() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  virtual void e_tally(class MLIAPData *);
  void v_tally(int, int, double *, double *);
  void init_style() override;
  double init_one(int, int) override;
  double memory_usage() override;
  void *extract(const char *, int &) override;
  void *extract_peratom(const char *, int &) override;

  // Per-atom custom outputs of unified Python models, read by fix pair.
  // The model declares them at load time, so fix pair can size its columns;
  // it publishes values during compute_forces() with data.set_custom_output().
  void declare_custom_output(const std::string &name, int ncols);
  void set_custom_output(const std::string &name, const double *values, const long *shape,
                         int ndim);
  bool custom_output_requested(const std::string &name) const;

 protected:
  virtual void allocate();
  void clear_custom_outputs();
  int custom_output_ncols(const std::string &name) const;

  struct CustomOutput {
    int ncols = 0;              // 0: vector, > 0: ncols columns, < 0: -ncols * natoms columns
    bool referenced = false;    // some fix pair reads this output
    bool triggered = false;     // some fix pair reads it with a trigger flag
    int flag = 0;               // trigger flag "<name>_flag", set by fix pair on its steps
    bool valid = false;         // published during the current compute()
    std::vector<double> values;
    std::vector<double *> rows;
  };
  std::map<std::string, CustomOutput> custom_outputs;

  class MLIAPModel *model;
  class MLIAPDescriptor *descriptor;
  class MLIAPData *data;
  bool is_child;
};

}    // namespace LAMMPS_NS

#endif
#endif
