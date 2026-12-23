////////////////////////////////////////////////////////////////////////
/// \file  NucleonDecayAlg_simulateDecay_test.cc
/// \brief Characterization tests of evgen::nucleondecay::simulateDecay
///
/// Line numbers (L...) refer to NucleonDecay_module.cc at v11_01_02.
/// A stub stands in for GENIE's generator, so no tune is needed. Building the
/// interaction looks up particles, so $GENIE is needed.
////////////////////////////////////////////////////////////////////////

#define BOOST_TEST_MODULE (NucleonDecayAlg_simulateDecay_test)
#include "boost/test/unit_test.hpp"

#include "RequireGenieEnv.h"
#include "larsim/EventGenerator/GENIE/NucleonDecayAlg.h"

#include "Framework/EventGen/EventRecordVisitorI.h"
#include "Framework/GHEP/GHepFlags.h"
#include "Framework/GHEP/GHepParticle.h"
#include "Framework/GHEP/GHepStatus.h"
#include "Framework/Interaction/Interaction.h"

#include "TBits.h"
#include "TLorentzVector.h"

#include <functional>
#include <stdexcept>
#include <utility>

namespace nd = evgen::nucleondecay;

namespace {

  /// What the generator was handed on its last call
  struct Seen {
    int calls{0};
    genie::GHepRecord const* record{nullptr};
    bool hasSummary{false};
    int entries{-1};
    int target{0};
    int Z{0};
    int A{0};
    int probe{-1};
    int nucleon{-1};
    int decayMode{-1};
    genie::InteractionType_t interaction{genie::kIntNull};
    genie::ScatteringType_t scattering{genie::kScNull};
  };

  class StubGenerator : public genie::EventRecordVisitorI {
  public:
    using Action = std::function<void(genie::GHepRecord&)>;

    explicit StubGenerator(Action action = {}) : fAction{std::move(action)} {}

    void ProcessEventRecord(genie::GHepRecord* record) const override
    {
      ++seen.calls;
      seen.record = record;
      seen.entries = record->GetEntries();
      genie::Interaction const* summary = record->Summary();
      seen.hasSummary = summary != nullptr;
      if (summary) {
        auto const& init = summary->InitState();
        seen.target = init.TgtPdg();
        seen.Z = init.Tgt().Z();
        seen.A = init.Tgt().A();
        seen.probe = init.ProbePdg();
        seen.nucleon = init.Tgt().HitNucPdg();
        seen.decayMode = summary->ExclTag().DecayMode();
        seen.interaction = summary->ProcInfo().InteractionTypeId();
        seen.scattering = summary->ProcInfo().ScatteringTypeId();
      }
      if (fAction) fAction(*record);
    }

    mutable Seen seen;

  private:
    Action fAction;
  };

  void addArgon(genie::GHepRecord& record)
  {
    TLorentzVector const p4{0., 0., 0., 37.2155259};
    TLorentzVector const x4{0., 0., 0., 0.};
    record.AddParticle(1000180400, genie::kIStInitialState, -1, -1, -1, -1, p4, x4);
  }

  void addProton(genie::GHepRecord& record)
  {
    TLorentzVector const p4{0.1, -0.2, 0.05, 0.95};
    TLorentzVector const x4{1., 2., 3., 0.};
    record.AddParticle(2212, genie::kIStDecayedState, 0, -1, -1, -1, p4, x4);
  }

}

BOOST_FIXTURE_TEST_SUITE(simulateDecay, RequireGenieEnv)

BOOST_AUTO_TEST_CASE(generator_is_called_once_on_an_empty_argon40_record)
{
  StubGenerator const generator;
  nd::Config const config{genie::kNDN2nubarK, 2212};

  auto const event = nd::simulateDecay(config, generator);

  BOOST_TEST(generator.seen.calls == 1);    // L122
  BOOST_TEST(generator.seen.entries == 0);  // L115: a new record
  BOOST_TEST(generator.seen.hasSummary);    // L119 comes before L122
  BOOST_TEST(generator.seen.target == 1000180400); // L116: always argon
  BOOST_TEST(generator.seen.Z == 18);
  BOOST_TEST(generator.seen.A == 40);
  BOOST_TEST(generator.seen.probe == 0); // L118: NDecay builds a state with no probe
  BOOST_TEST(generator.seen.nucleon == 2212);
  BOOST_TEST(generator.seen.decayMode == 19); // L117: kNDN2nubarK as an integer
  BOOST_TEST(generator.seen.interaction == genie::kIntNDecay);
  BOOST_TEST(generator.seen.scattering == genie::kScNull);
  // L122 hands over the record itself, and the same record goes on to be converted
  BOOST_REQUIRE(event);
  BOOST_TEST(generator.seen.record == event.get());
  BOOST_TEST(event->GetEntries() == 0);
}

BOOST_AUTO_TEST_CASE(configured_nucleon_is_passed_on)
{
  StubGenerator const generator;
  nd::Config const config{genie::kNDN2eppi, 2112};

  auto const event = nd::simulateDecay(config, generator);

  // L118: the nucleon is the configured one, the target stays argon (L116)
  BOOST_TEST(generator.seen.nucleon == 2112);
  BOOST_TEST(generator.seen.decayMode == 1);
  BOOST_TEST(generator.seen.target == 1000180400);
}

BOOST_AUTO_TEST_CASE(every_decay_mode_is_passed_on_as_an_integer)
{
  StubGenerator const generator;

  // NucleonDecayMode.h: values 0 to 46 and 49 to 60
  for (int mode = 0; mode <= 60; ++mode) {
    if (mode == 47 || mode == 48) continue;
    BOOST_TEST_CONTEXT("decay mode " << mode)
    {
      nd::Config const config{static_cast<genie::NucleonDecayMode_t>(mode), 2212};
      auto const event = nd::simulateDecay(config, generator);
      // L117-118: a plain cast; no mode is filtered or changed
      BOOST_TEST(generator.seen.decayMode == mode);
      BOOST_TEST(generator.seen.nucleon == 2212);
    }
  }
  BOOST_TEST(generator.seen.calls == 59);
}

BOOST_AUTO_TEST_CASE(nucleon_code_zero_reaches_the_generator_issue4)
{
  StubGenerator const generator;
  nd::Config const config{genie::kNDN2nubarK, 0};

  auto const event = nd::simulateDecay(config, generator);

  // L118-122 have no check on dpdg
  BOOST_TEST(generator.seen.calls == 1);
  BOOST_TEST(generator.seen.nucleon == 0);
}

BOOST_AUTO_TEST_CASE(returned_record_holds_what_the_generator_added)
{
  StubGenerator const generator{[](genie::GHepRecord& record) {
    addArgon(record);
    addProton(record);
  }};
  nd::Config const config{genie::kNDN2nubarK, 2212};

  auto const event = nd::simulateDecay(config, generator);

  // L122, L157: the record that is converted is the one the generator filled
  BOOST_REQUIRE_EQUAL(event->GetEntries(), 2);
  BOOST_TEST(event->Particle(0)->Pdg() == 1000180400);
  BOOST_TEST(event->Particle(1)->Pdg() == 2212);
  BOOST_TEST((event->Summary() != nullptr));
}

BOOST_AUTO_TEST_CASE(each_call_starts_from_a_new_record)
{
  StubGenerator const generator{[](genie::GHepRecord& record) { addArgon(record); }};
  nd::Config const config{genie::kNDN2nubarK, 2212};

  auto const first = nd::simulateDecay(config, generator);
  auto const second = nd::simulateDecay(config, generator);

  // L115: one new record per event, so nothing is carried over
  BOOST_TEST(generator.seen.calls == 2);
  BOOST_TEST(generator.seen.entries == 0);
  BOOST_TEST(first.get() != second.get());
  BOOST_TEST(first->GetEntries() == 1);
  BOOST_TEST(second->GetEntries() == 1);
}

BOOST_AUTO_TEST_CASE(failed_event_is_returned_not_rejected_issue5)
{
  // A flagged event with no decay products
  StubGenerator const generator{[](genie::GHepRecord& record) {
    addArgon(record);
    record.EventFlags()->SetBitNumber(genie::kGenericErr);
  }};
  nd::Config const config{genie::kNDN2nubarK, 2212};

  auto const event = nd::simulateDecay(config, generator);

  // L122-131: neither the flags nor the contents are checked, and there is no retry
  BOOST_REQUIRE(event);
  BOOST_TEST(event->IsUnphysical());
  BOOST_TEST(event->GetEntries() == 1);
  BOOST_TEST(generator.seen.calls == 1);
}

BOOST_AUTO_TEST_CASE(generator_exception_reaches_the_caller)
{
  StubGenerator const generator{
    [](genie::GHepRecord&) { throw std::runtime_error{"from the generator"}; }};
  nd::Config const config{genie::kNDN2nubarK, 2212};

  // L122 is not inside a try block
  BOOST_CHECK_THROW(nd::simulateDecay(config, generator), std::runtime_error);
  BOOST_TEST(generator.seen.calls == 1);
}

BOOST_AUTO_TEST_SUITE_END()
