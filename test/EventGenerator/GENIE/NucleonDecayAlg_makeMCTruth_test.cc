////////////////////////////////////////////////////////////////////////
/// \file  NucleonDecayAlg_makeMCTruth_test.cc
/// \brief Characterization tests of evgen::nucleondecay::makeMCTruth
///
/// Line numbers (L...) refer to NucleonDecay_module.cc at v11_01_02.
/// The records are built by hand; they need $GENIE for masses, but no tune.
////////////////////////////////////////////////////////////////////////

#define BOOST_TEST_MODULE (NucleonDecayAlg_makeMCTruth_test)
#include "boost/test/unit_test.hpp"

#include "RequireGenieEnv.h"
#include "larsim/EventGenerator/GENIE/NucleonDecayAlg.h"

#include "Framework/GHEP/GHepFlags.h"
#include "Framework/GHEP/GHepParticle.h"
#include "Framework/GHEP/GHepStatus.h"

#include "nusimdata/SimulationBase/MCParticle.h"

#include "TBits.h"
#include "TLorentzVector.h"
#include "TVector3.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace nd = evgen::nucleondecay;

namespace {

  struct Entry {
    int pdg;
    genie::GHepStatus_t status;
    int mother;
    double px, py, pz, e; // GeV
  };

  // p -> anti-nu_mu K+ in argon. Daughters of each mother are adjacent, so that
  // GHepRecord keeps the order of insertion.
  std::vector<Entry> const decay{
    {1000180400, genie::kIStInitialState, -1, 0., 0., 0., 37.2155259},
    {2212, genie::kIStDecayedState, 0, 0.1, -0.2, 0.05, 0.95},
    {1000170390, genie::kIStStableFinalState, 0, -0.1, 0.2, -0.05, 36.29},
    {-14, genie::kIStStableFinalState, 1, 0.25, 0.125, -0.125, 0.3125},
    {321, genie::kIStHadronInTheNucleus, 1, -0.15, -0.325, 0.175, 0.62},
    {321, genie::kIStStableFinalState, 4, -0.14, -0.31, 0.17, 0.60}};

  nd::Vertex const vertex{12.5, -340.25, 1000.125}; // cm

  void fill(genie::EventRecord& record, std::vector<Entry> const& entries)
  {
    double offset = 0.;
    for (auto const& p : entries) {
      // Position in the nucleus [fm] and time [ys] are not zero, so that a change
      // which adds them to the vertex shows up
      record.AddParticle(p.pdg,
                         p.status,
                         p.mother,
                         -1,
                         -1,
                         -1,
                         p.px,
                         p.py,
                         p.pz,
                         p.e,
                         1. + offset,
                         -2. - offset,
                         3. + offset,
                         4. + offset);
      offset += 1.;
    }
    // Check the fixture itself: GHepRecord may rearrange what it is given
    BOOST_REQUIRE_EQUAL(record.GetEntries(), static_cast<int>(entries.size()));
    for (std::size_t i = 0; i < entries.size(); ++i) {
      BOOST_REQUIRE_EQUAL(record.Particle(i)->Pdg(), entries[i].pdg);
      BOOST_REQUIRE_EQUAL(record.Particle(i)->FirstMother(), entries[i].mother);
    }
  }

}

BOOST_FIXTURE_TEST_SUITE(makeMCTruth, RequireGenieEnv)

BOOST_AUTO_TEST_CASE(empty_record_gives_empty_truth_of_unknown_origin)
{
  genie::EventRecord record;

  simb::MCTruth const truth = nd::makeMCTruth(record, vertex);

  // L165: Next() returns null at once, so L179 never runs
  BOOST_TEST(truth.NParticles() == 0);
  // L183 runs after the loop whatever the record holds
  BOOST_TEST(truth.Origin() == simb::kUnknown);
  BOOST_TEST(!truth.NeutrinoSet());
}

BOOST_AUTO_TEST_CASE(particles_keep_record_order_with_sequential_track_ids)
{
  genie::EventRecord record;
  fill(record, decay);

  simb::MCTruth const truth = nd::makeMCTruth(record, vertex);

  // L165, L179: one MCParticle per record entry, appended in record order, none filtered
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 6);
  for (int i = 0; i < truth.NParticles(); ++i) {
    BOOST_TEST_CONTEXT("particle " << i)
    {
      auto const& out = truth.GetParticle(i);
      auto const& in = decay[i];
      BOOST_TEST(out.TrackId() == i);                               // L162, L181
      BOOST_TEST(out.PdgCode() == in.pdg);                          // L168
      BOOST_TEST(out.Mother() == in.mother);                        // L168 FirstMother()
      BOOST_TEST(out.StatusCode() == static_cast<int>(in.status));  // L168
      BOOST_TEST(out.Process() == "primary");                       // L163, L168
      BOOST_TEST(out.NumberDaughters() == 0); // L157-182 never call AddDaughter
    }
  }
  BOOST_TEST(truth.Origin() == simb::kUnknown); // L183
  BOOST_TEST(!truth.NeutrinoSet());             // L157-184 never set neutrino information
}

BOOST_AUTO_TEST_CASE(mass_is_the_pdg_mass_not_the_invariant_mass)
{
  genie::EventRecord record;
  fill(record, decay);

  simb::MCTruth const truth = nd::makeMCTruth(record, vertex);

  BOOST_REQUIRE_EQUAL(truth.NParticles(), 6);
  for (int i = 0; i < truth.NParticles(); ++i) {
    BOOST_TEST_CONTEXT("particle " << i)
    {
      // L168 passes part->Mass(), the PDG table mass; copied, so exact
      BOOST_TEST(truth.GetParticle(i).Mass() == record.Particle(i)->Mass());
    }
  }
  // The proton in the record is off shell (invariant mass 0.922 GeV)
  auto const& proton = truth.GetParticle(1);
  BOOST_TEST(proton.Mass() > 0.93);
  BOOST_TEST(proton.Mass() < 0.94);
}

BOOST_AUTO_TEST_CASE(momentum_is_copied_exactly)
{
  genie::EventRecord record;
  fill(record, decay);

  simb::MCTruth const truth = nd::makeMCTruth(record, vertex);

  BOOST_REQUIRE_EQUAL(truth.NParticles(), 6);
  for (int i = 0; i < truth.NParticles(); ++i) {
    BOOST_TEST_CONTEXT("particle " << i)
    {
      // L171-172: (Px, Py, Pz, E) of the record, no boost, rotation or unit change
      TLorentzVector const& mom = truth.GetParticle(i).Momentum(0);
      BOOST_TEST(mom.Px() == decay[i].px);
      BOOST_TEST(mom.Py() == decay[i].py);
      BOOST_TEST(mom.Pz() == decay[i].pz);
      BOOST_TEST(mom.E() == decay[i].e);
    }
  }
}

BOOST_AUTO_TEST_CASE(every_particle_sits_at_the_vertex_at_time_zero_issue6)
{
  genie::EventRecord record;
  fill(record, decay); // statuses 0, 3, 1 and 14

  simb::MCTruth const truth = nd::makeMCTruth(record, vertex);

  BOOST_REQUIRE_EQUAL(truth.NParticles(), 6);
  for (int i = 0; i < truth.NParticles(); ++i) {
    BOOST_TEST_CONTEXT("particle " << i)
    {
      auto const& out = truth.GetParticle(i);
      BOOST_REQUIRE_EQUAL(out.NumberTrajectoryPoints(), 1u); // L172
      // L170: (X0, Y0, Z0, 0) for every status; the comment at L161 says otherwise.
      // The position inside the nucleus (Vx, Vy, Vz, Vt) is not added.
      TLorentzVector const& pos = out.Position(0);
      BOOST_TEST(pos.X() == 12.5);
      BOOST_TEST(pos.Y() == -340.25);
      BOOST_TEST(pos.Z() == 1000.125);
      BOOST_TEST(pos.T() == 0.);
      // L157-182 never call SetGvtx, so it keeps the constructor's zeros
      BOOST_TEST(out.Gvx() == 0.);
      BOOST_TEST(out.Gvy() == 0.);
      BOOST_TEST(out.Gvz() == 0.);
      BOOST_TEST(out.Gvt() == 0.);
    }
  }
}

BOOST_AUTO_TEST_CASE(polarization_angles_become_a_vector_when_set)
{
  genie::EventRecord record;
  fill(record, decay);
  double const theta = 0.5, phi = 1.25;
  record.Particle(3)->SetPolarization(theta, phi);

  simb::MCTruth const truth = nd::makeMCTruth(record, vertex);

  BOOST_REQUIRE_EQUAL(truth.NParticles(), 6);
  // L173-176: PolzIsSet() is true, so GetPolarization() gives the unit vector
  // (sin t cos p, sin t sin p, cos t). Computed values, hence a tolerance.
  TVector3 const& polz = truth.GetParticle(3).Polarization();
  BOOST_TEST(polz.X() == std::sin(theta) * std::cos(phi), boost::test_tools::tolerance(1e-12));
  BOOST_TEST(polz.Y() == std::sin(theta) * std::sin(phi), boost::test_tools::tolerance(1e-12));
  BOOST_TEST(polz.Z() == std::cos(theta), boost::test_tools::tolerance(1e-12));
}

BOOST_AUTO_TEST_CASE(zero_polarization_angles_count_as_set)
{
  genie::EventRecord record;
  fill(record, decay);
  record.Particle(3)->SetPolarization(0., 0.);

  simb::MCTruth const truth = nd::makeMCTruth(record, vertex);

  BOOST_REQUIRE_EQUAL(truth.NParticles(), 6);
  // L173: unset is marked by -999, so zero angles are set: vector (0, 0, 1), exact
  TVector3 const& polz = truth.GetParticle(3).Polarization();
  BOOST_TEST(polz.X() == 0.);
  BOOST_TEST(polz.Y() == 0.);
  BOOST_TEST(polz.Z() == 1.);
}

BOOST_AUTO_TEST_CASE(unset_polarization_leaves_a_zero_vector)
{
  genie::EventRecord record;
  fill(record, decay);

  simb::MCTruth const truth = nd::makeMCTruth(record, vertex);

  BOOST_REQUIRE_EQUAL(truth.NParticles(), 6);
  for (int i = 0; i < truth.NParticles(); ++i) {
    BOOST_TEST_CONTEXT("particle " << i)
    {
      // L173 false: SetPolarization is skipped, the MCParticle default stays
      TVector3 const& polz = truth.GetParticle(i).Polarization();
      BOOST_TEST(polz.X() == 0.);
      BOOST_TEST(polz.Y() == 0.);
      BOOST_TEST(polz.Z() == 0.);
    }
  }
}

BOOST_AUTO_TEST_CASE(rescatter_code_is_copied_including_the_unset_value)
{
  genie::EventRecord record;
  fill(record, decay);
  record.Particle(5)->SetRescatterCode(3);

  simb::MCTruth const truth = nd::makeMCTruth(record, vertex);

  BOOST_REQUIRE_EQUAL(truth.NParticles(), 6);
  // L178 runs for every particle: GHepParticle's unset value is -1, which
  // replaces MCParticle's own "uninitialized" value
  for (int i = 0; i < 5; ++i) {
    BOOST_TEST_CONTEXT("particle " << i) { BOOST_TEST(truth.GetParticle(i).Rescatter() == -1); }
  }
  BOOST_TEST(truth.GetParticle(5).Rescatter() == 3);
}

BOOST_AUTO_TEST_CASE(code_zero_particle_is_copied_with_zero_mass_issue4)
{
  // What the notes expect from a profile build with DecayedNucleon resolved to 0:
  // nucleus, a particle with code 0, and the remnant
  std::vector<Entry> const noProducts{
    {1000180400, genie::kIStInitialState, -1, 0., 0., 0., 37.2155259},
    {0, genie::kIStDecayedState, 0, 0.1, -0.2, 0.05, 0.25},
    {1000180390, genie::kIStStableFinalState, 0, -0.1, 0.2, -0.05, 36.29}};
  genie::EventRecord record;
  fill(record, noProducts);

  simb::MCTruth const truth = nd::makeMCTruth(record, vertex);

  // L165-182 have no filter on the PDG code
  BOOST_REQUIRE_EQUAL(truth.NParticles(), 3);
  auto const& zero = truth.GetParticle(1);
  BOOST_TEST(zero.TrackId() == 1);
  BOOST_TEST(zero.PdgCode() == 0);
  BOOST_TEST(zero.Mother() == 0);
  // GENIE's table lists code 0 (Rootino) with mass 0 (L168)
  BOOST_TEST(zero.Mass() == 0.);
}

BOOST_AUTO_TEST_CASE(record_with_error_flag_is_converted_issue5)
{
  genie::EventRecord record;
  fill(record, decay);
  record.EventFlags()->SetBitNumber(genie::kGenericErr);
  BOOST_REQUIRE(record.IsUnphysical());

  simb::MCTruth const truth = nd::makeMCTruth(record, vertex);

  // L157-184 never look at the event flags
  BOOST_TEST(truth.NParticles() == 6);
}

BOOST_AUTO_TEST_SUITE_END()
