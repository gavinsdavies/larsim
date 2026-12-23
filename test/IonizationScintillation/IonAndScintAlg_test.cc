/**
 * @file    IonAndScintAlg_test.cc
 * @brief   Characterization tests for `larg4::makeIonAndScintDeposits()`.
 * @see     `larsim/IonizationScintillation/IonAndScintAlg.h`
 *
 * The tests record what the original `IonAndScint` module did at larsim v11_01_02, including
 * behaviour that looks wrong. "Original Lnnn" is a line of `IonAndScint_module.cc` at that tag.
 * "issueN" is the number in the list of suspected pre-existing issues of the migration notes.
 *
 * Fakes replace the calculator, the space charge provider, the gap tool and the detector
 * properties. `larg4::ISCalc` looks up `detinfo::LArPropertiesService` in its constructor, so
 * the cases with deposits register a stand-in for that one service with an art services
 * manager. No geometry, random engine or FHiCL file is used.
 */

// Boost libraries
#define BOOST_TEST_MODULE (IonAndScintAlg_test)
#include "boost/test/unit_test.hpp"

// C/C++ standard libraries (first: the headers below use std::string and std::runtime_error)
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// LArSoft libraries
#include "larcoreobj/SimpleTypesAndConstants/geo_vectors.h"
#include "lardata/DetectorInfoServices/LArPropertiesService.h"
#include "lardataalg/DetectorInfo/DetectorProperties.h"
#include "lardataalg/DetectorInfo/DetectorPropertiesData.h"
#include "lardataalg/DetectorInfo/LArPropertiesStandard.h"
#include "lardataobj/Simulation/SimEnergyDeposit.h"
#include "larevt/SpaceCharge/SpaceCharge.h"
#include "larsim/IonizationScintillation/IGapChargeTransport.hh"
#include "larsim/IonizationScintillation/ISCalc.h"
#include "larsim/IonizationScintillation/IonAndScintAlg.h"

// framework libraries, only to provide the service that the ISCalc constructor needs
#include "art/Framework/Services/Registry/ActivityRegistry.h"
#include "art/Framework/Services/Registry/ServicesManager.h"
#include "art/Utilities/SharedResource.h"
#include "fhiclcpp/ParameterSet.h"

//------------------------------------------------------------------------------
namespace {

  std::string const kActiveVolume = "volTPCActive";
  std::string const kGapVolume = "volEnclosureTPC";

  [[noreturn]] void notExpected()
  {
    throw std::logic_error{"a method the algorithm should not reach was called"};
  }

  //----------------------------------------------------------------------------
  // The algorithm only hands the detector properties to the calculator, and the fake
  // calculator does not read them. Every method therefore throws.
  class UnreadDetectorProperties : public detinfo::DetectorProperties {
  public:
    using detinfo::DetectorProperties::Density;

    double Efield(unsigned int) const override { notExpected(); }
    double DriftVelocity(double, double) const override { notExpected(); }
    double BirksCorrection(double) const override { notExpected(); }
    double BirksCorrection(double, double) const override { notExpected(); }
    double ModBoxCorrection(double) const override { notExpected(); }
    double ModBoxCorrection(double, double) const override { notExpected(); }
    double ElectronLifetime() const override { notExpected(); }
    double Density(double) const override { notExpected(); }
    double Temperature() const override { notExpected(); }
    double Eloss(double, double, double) const override { notExpected(); }
    double ElossVar(double, double) const override { notExpected(); }
    double ElectronsToADC() const override { notExpected(); }
    unsigned int NumberTimeSamples() const override { notExpected(); }
    unsigned int ReadOutWindowSize() const override { notExpected(); }
    double TimeOffsetU() const override { notExpected(); }
    double TimeOffsetV() const override { notExpected(); }
    double TimeOffsetZ() const override { notExpected(); }
    bool SimpleBoundary() const override { notExpected(); }
    detinfo::DetectorPropertiesData DataFor(detinfo::DetectorClocksData const&) const override
    {
      notExpected();
    }
  };

  //----------------------------------------------------------------------------
  // Spatial SCE is on when an offset function is given. The E field SCE flag is always on, to
  // show that it does not switch the position shift on.
  class FakeSpaceCharge : public spacecharge::SpaceCharge {
  public:
    using Offsets_t = std::function<geo::Vector_t(geo::Point_t const&)>;

    FakeSpaceCharge() = default;
    explicit FakeSpaceCharge(Offsets_t offsets) : fOffsets{std::move(offsets)} {}

    bool EnableSimSpatialSCE() const override { return static_cast<bool>(fOffsets); }
    bool EnableSimEfieldSCE() const override { return true; }
    bool EnableCorrSCE() const override { return false; }
    bool EnableCalSpatialSCE() const override { return false; }
    bool EnableCalEfieldSCE() const override { return false; }

    geo::Vector_t GetPosOffsets(geo::Point_t const& point) const override
    {
      queried.push_back(point);
      return fOffsets ? fOffsets(point) : geo::Vector_t{100., 100., 100.};
    }
    geo::Vector_t GetEfieldOffsets(geo::Point_t const&) const override { notExpected(); }
    geo::Vector_t GetCalPosOffsets(geo::Point_t const&, int const&) const override
    {
      notExpected();
    }
    geo::Vector_t GetCalEfieldOffsets(geo::Point_t const&, int const&) const override
    {
      notExpected();
    }

    mutable std::vector<geo::Point_t> queried;

  private:
    Offsets_t fOffsets;
  };

  // Offsets that depend on the point, exact in binary: for (8, 4, 2) they are (1, 1, 1) and
  // for (16, 12, 6) they are (2, 3, 3).
  geo::Vector_t pointDependentOffsets(geo::Point_t const& p)
  {
    return geo::Vector_t{p.X() / 8., p.Y() / 4., p.Z() / 2.};
  }

  //----------------------------------------------------------------------------
  // GetOffset() always returns the same shifted start. The charge it returns is given by a
  // function of the call number (from 0) and of the number of electrons passed in.
  class FakeGapTool : public gap::IGapChargeTransport {
  public:
    using Charge_t = std::function<float(std::size_t, float)>;

    struct Call {
      double x;
      double y;
      double z;
      float n;
      float returned;
    };

    explicit FakeGapTool(Charge_t charge) : fCharge{std::move(charge)} {}

    std::pair<geo::Point_t, float> GetOffset(double x, double y, double z, float n) const override
    {
      float const moved = fCharge(calls.size(), n);
      calls.push_back({x, y, z, n, moved});
      return {geo::Point_t{100., 5., 3.}, moved};
    }
    std::string Volume() const override
    {
      ++volumeCalls;
      return kGapVolume;
    }
    double MaxGap() const override
    {
      ++maxGapCalls;
      return 1.;
    }

    mutable std::vector<Call> calls;
    mutable unsigned int volumeCalls = 0;
    mutable unsigned int maxGapCalls = 0;

  private:
    Charge_t fCharge;
  };

  // A tool that returns the listed charges, one per call.
  FakeGapTool::Charge_t charges(std::vector<float> values)
  {
    return [values = std::move(values)](std::size_t call, float) { return values.at(call); };
  }

  //----------------------------------------------------------------------------
  // Returns the listed results, one per call. Construct it only while ArtServices is alive.
  class FakeISCalc : public larg4::ISCalc {
  public:
    explicit FakeISCalc(std::vector<larg4::ISCalcData> results) : fResults{std::move(results)} {}

    larg4::ISCalcData CalcIonAndScint(detinfo::DetectorPropertiesData const& detProp,
                                      sim::SimEnergyDeposit const& edep) override
    {
      auto const& result = fResults.at(trackIDs.size());
      trackIDs.push_back(edep.TrackID());
      detProps.push_back(&detProp);
      return result;
    }
    double EFieldAtStep(double, sim::SimEnergyDeposit const&) override { notExpected(); }

    std::vector<int> trackIDs;
    std::vector<detinfo::DetectorPropertiesData const*> detProps;

  private:
    std::vector<larg4::ISCalcData> fResults;
  };

  // The energy in ISCalcData is not read by the algorithm; it gets a value no row should have.
  larg4::ISCalcData quanta(double electrons, double photons, double ratio = 0.25)
  {
    return {999., electrons, photons, ratio};
  }

  //----------------------------------------------------------------------------
  class FakeLArPropertiesService : public detinfo::LArPropertiesService {
  public:
    // Only has to be non-null: the fake calculator never reads the properties.
    provider_type const* provider() const override { return &fProperties; }

  private:
    detinfo::LArPropertiesStandard fProperties{};
  };

  // The ServicesManager constructor makes itself the one that ServiceHandle looks in, and
  // put() hands it a ready-made service.
  class ArtServices {
  public:
    ArtServices()
    {
      fManager.put<detinfo::LArPropertiesService>(std::make_unique<FakeLArPropertiesService>());
    }

  private:
    art::ActivityRegistry fRegistry;
    art::detail::SharedResources fResources;
    art::ServicesManager fManager{fhicl::ParameterSet{}, fRegistry, fResources};
  };

  //----------------------------------------------------------------------------
  // The algorithm reads Energy, Start, End, StartT, EndT, TrackID, PdgCode and OrigTrackID.
  // The input photons, electrons and yield ratio get values that no output row should have.
  sim::SimEnergyDeposit makeEdep(int trackID,
                                 geo::Point_t const& start = {8., 4., 2.},
                                 geo::Point_t const& end = {16., 12., 6.})
  {
    return {-1,
            -2,
            -3.,
            1.25 * trackID,
            start,
            end,
            100. * trackID + 0.1,
            100. * trackID + 0.2,
            trackID,
            10 + trackID,
            1000 + trackID};
  }

  void checkRow(sim::SimEnergyDeposit const& row,
                sim::SimEnergyDeposit const& input,
                int photons,
                int electrons,
                geo::Point_t const& start,
                geo::Point_t const& end,
                double ratio = 0.25)
  {
    BOOST_TEST_CONTEXT("row from track " << input.TrackID())
    {
      BOOST_TEST(row.NumPhotons() == photons);
      BOOST_TEST(row.NumElectrons() == electrons);
      BOOST_TEST(row.ScintYieldRatio() == static_cast<double>(static_cast<float>(ratio)));
      BOOST_TEST(row.Energy() == input.Energy());
      BOOST_TEST(row.StartX() == start.X());
      BOOST_TEST(row.StartY() == start.Y());
      BOOST_TEST(row.StartZ() == start.Z());
      BOOST_TEST(row.EndX() == end.X());
      BOOST_TEST(row.EndY() == end.Y());
      BOOST_TEST(row.EndZ() == end.Z());
      BOOST_TEST(row.StartT() == input.StartT());
      BOOST_TEST(row.EndT() == input.EndT());
      BOOST_TEST(row.TrackID() == input.TrackID());
      BOOST_TEST(row.PdgCode() == input.PdgCode());
      BOOST_TEST(row.OrigTrackID() == input.OrigTrackID());
    }
  }

  // Positions of the default makeEdep() deposit and what the algorithm makes of them.
  geo::Point_t const kStart{8., 4., 2.};
  geo::Point_t const kEnd{16., 12., 6.};
  // pointDependentOffsets, original L267-273: x is subtracted, y and z are added.
  geo::Point_t const kShiftedStart{7., 5., 3.};
  geo::Point_t const kShiftedEnd{14., 15., 9.};
  // FakeGapTool start, and original L327-329: end + (tool start - input start).
  geo::Point_t const kMovedStart{100., 5., 3.};
  geo::Point_t const kMovedEnd{108., 13., 7.};

} // local namespace

//------------------------------------------------------------------------------
// No service is needed: there is no calculator.
BOOST_AUTO_TEST_CASE(empty_input_with_null_calculator_returns_empty_outputs)
{
  UnreadDetectorProperties const properties;
  detinfo::DetectorPropertiesData const detProp{properties, 0., {}, {}};
  FakeSpaceCharge const sce{pointDependentOffsets};
  FakeGapTool const tool{charges({})};

  // Original L237: the loop body never runs, so the null calculator is not dereferenced
  // (L248) and Volume() is not called (L238). The extracted loop (.cxx L31) is the same.
  auto const result =
    larg4::makeIonAndScintDeposits({true}, {}, kGapVolume, detProp, sce, &tool, nullptr);

  BOOST_TEST(result.deposits.empty());
  BOOST_TEST(result.priorSCE.empty());
  BOOST_TEST(tool.volumeCalls == 0u);
  BOOST_TEST(tool.maxGapCalls == 0u);
  BOOST_TEST(sce.queried.empty());
}

//------------------------------------------------------------------------------
BOOST_FIXTURE_TEST_CASE(no_gap_tool_writes_one_row_per_deposit_in_input_order, ArtServices)
{
  UnreadDetectorProperties const properties;
  detinfo::DetectorPropertiesData const detProp{properties, 0., {}, {}};
  FakeSpaceCharge const sce;
  geo::Point_t const start{10.1, 20.2, 30.3}; // not representable in float
  geo::Point_t const end{40.4, 50.7, 60.6};
  std::vector<sim::SimEnergyDeposit> const edeps{
    makeEdep(3, start, end), makeEdep(1, start, end), makeEdep(2, start, end)};
  FakeISCalc calc{{quanta(200.5, 100.4, 0.1), quanta(3.5, 2.5, 0.3), quanta(0.4, 7., 0.75)}};

  auto const result =
    larg4::makeIonAndScintDeposits({false}, edeps, kActiveVolume, detProp, sce, nullptr, &calc);

  // Original L248: one calculator call per deposit, in input order (L237).
  std::vector<int> const order{3, 1, 2};
  BOOST_TEST(calc.trackIDs == order, boost::test_tools::per_element());
  for (auto const* seen : calc.detProps) {
    BOOST_TEST(seen == &detProp);
  }

  // Original L251-253: counts are rounded half away from zero, the ratio is cast to float.
  // L277-288: not a gap, one row. L262 is false, so positions are copied as doubles (L255-256).
  BOOST_TEST_REQUIRE(result.deposits.size() == 3u);
  checkRow(result.deposits[0], edeps[0], 100, 201, start, end, 0.1);
  checkRow(result.deposits[1], edeps[1], 3, 4, start, end, 0.3);
  checkRow(result.deposits[2], edeps[2], 7, 0, start, end, 0.75);
  BOOST_TEST(sce.queried.empty());

  // Original L348: the flag is off.
  BOOST_TEST(result.priorSCE.empty());
}

//------------------------------------------------------------------------------
BOOST_FIXTURE_TEST_CASE(other_volume_asks_volume_per_deposit_and_skips_gap_branch, ArtServices)
{
  UnreadDetectorProperties const properties;
  detinfo::DetectorPropertiesData const detProp{properties, 0., {}, {}};
  FakeSpaceCharge const sce;
  FakeGapTool const tool{charges({})};
  std::vector<sim::SimEnergyDeposit> const edeps{makeEdep(1), makeEdep(2)};
  FakeISCalc calc{{quanta(10., 20.), quanta(30., 40.)}};

  auto const result =
    larg4::makeIonAndScintDeposits({false}, edeps, kActiveVolume, detProp, sce, &tool, &calc);

  // Original L238: Volume() is called for every deposit and does not match, so L242-246 and
  // L291-343 are skipped.
  BOOST_TEST(tool.volumeCalls == 2u);
  BOOST_TEST(tool.maxGapCalls == 0u);
  BOOST_TEST(tool.calls.empty());
  BOOST_TEST_REQUIRE(result.deposits.size() == 2u);
  checkRow(result.deposits[0], edeps[0], 20, 10, kStart, kEnd);
  checkRow(result.deposits[1], edeps[1], 40, 30, kStart, kEnd);
}

//------------------------------------------------------------------------------
BOOST_FIXTURE_TEST_CASE(spatial_sce_subtracts_x_adds_yz_and_prior_rows_stay_unshifted,
                        ArtServices)
{
  UnreadDetectorProperties const properties;
  detinfo::DetectorPropertiesData const detProp{properties, 0., {}, {}};
  FakeSpaceCharge const sce{pointDependentOffsets};
  geo::Point_t const start2{24., 8., 4.}; // offsets (3, 2, 2)
  geo::Point_t const end2{32., 16., 8.};  // offsets (4, 4, 4)
  std::vector<sim::SimEnergyDeposit> const edeps{makeEdep(2), makeEdep(1, start2, end2)};
  FakeISCalc calc{{quanta(10., 20.), quanta(30., 40.)}};

  auto const result =
    larg4::makeIonAndScintDeposits({true}, edeps, kActiveVolume, detProp, sce, nullptr, &calc);

  // Original L263-265: the start is looked up, then the end, deposit by deposit.
  std::vector<geo::Point_t> const points{kStart, kEnd, start2, end2};
  BOOST_TEST_REQUIRE(sce.queried.size() == points.size());
  for (std::size_t i = 0; i < points.size(); ++i) {
    BOOST_TEST(sce.queried[i].X() == points[i].X());
    BOOST_TEST(sce.queried[i].Y() == points[i].Y());
    BOOST_TEST(sce.queried[i].Z() == points[i].Z());
  }

  // Original L266-273 and L277-288: main rows carry the shifted positions.
  BOOST_TEST_REQUIRE(result.deposits.size() == 2u);
  checkRow(result.deposits[0], edeps[0], 20, 10, kShiftedStart, kShiftedEnd);
  checkRow(result.deposits[1], edeps[1], 40, 30, {21., 10., 6.}, {28., 20., 12.});

  // Original L348-359: prior-SCE rows use edepi.Start() and End(), not the shifted copies.
  BOOST_TEST_REQUIRE(result.priorSCE.size() == 2u);
  checkRow(result.priorSCE[0], edeps[0], 20, 10, kStart, kEnd);
  checkRow(result.priorSCE[1], edeps[1], 40, 30, start2, end2);
}

//------------------------------------------------------------------------------
BOOST_FIXTURE_TEST_CASE(spatial_sce_casts_shifted_positions_to_float_issue7, ArtServices)
{
  UnreadDetectorProperties const properties;
  detinfo::DetectorPropertiesData const detProp{properties, 0., {}, {}};
  FakeSpaceCharge const sce{
    [](geo::Point_t const&) { return geo::Vector_t{0.5, 0.25, 0.125}; }};
  std::vector<sim::SimEnergyDeposit> const edeps{
    makeEdep(1, {10.1, 20.2, 30.3}, {40.4, 50.7, 60.6})};
  FakeISCalc calc{{quanta(10., 20.)}};

  auto const result =
    larg4::makeIonAndScintDeposits({false}, edeps, kActiveVolume, detProp, sce, nullptr, &calc);

  // Original L267-273: each shifted coordinate goes through (float) before the point is built.
  geo::Point_t const start{static_cast<float>(10.1 - 0.5),
                           static_cast<float>(20.2 + 0.25),
                           static_cast<float>(30.3 + 0.125)};
  geo::Point_t const end{static_cast<float>(40.4 - 0.5),
                         static_cast<float>(50.7 + 0.25),
                         static_cast<float>(60.6 + 0.125)};
  BOOST_TEST_REQUIRE(result.deposits.size() == 1u);
  checkRow(result.deposits[0], edeps[0], 20, 10, start, end);
  BOOST_TEST(result.deposits[0].StartX() != 10.1 - 0.5);
  BOOST_TEST(result.deposits[0].EndZ() != 60.6 + 0.125);
}

//------------------------------------------------------------------------------
BOOST_FIXTURE_TEST_CASE(gap_negative_charge_writes_one_shifted_row_and_no_prior_row_issue1,
                        ArtServices)
{
  UnreadDetectorProperties const properties;
  detinfo::DetectorPropertiesData const detProp{properties, 0., {}, {}};
  FakeSpaceCharge const sce{pointDependentOffsets};
  FakeGapTool const tool{charges({-1.f})};
  std::vector<sim::SimEnergyDeposit> const edeps{makeEdep(1)};
  FakeISCalc calc{{quanta(200.5, 100.)}};

  auto const result =
    larg4::makeIonAndScintDeposits({true}, edeps, kGapVolume, detProp, sce, &tool, &calc);

  // Original L292-293: the tool gets the unshifted start and the rounded electron count.
  BOOST_TEST_REQUIRE(tool.calls.size() == 1u);
  BOOST_TEST(tool.calls[0].x == 8.);
  BOOST_TEST(tool.calls[0].y == 4.);
  BOOST_TEST(tool.calls[0].z == 2.);
  BOOST_TEST(tool.calls[0].n == 201.f);
  // Original L242-245: the calculator is not an ISCalcCorrelated, so MaxGap() is not asked for.
  BOOST_TEST(tool.volumeCalls == 1u);
  BOOST_TEST(tool.maxGapCalls == 0u);

  // Original L294-307: one ordinary row with the SCE shift, then `continue`, which also
  // skips the prior-SCE write at L348.
  BOOST_TEST_REQUIRE(result.deposits.size() == 1u);
  checkRow(result.deposits[0], edeps[0], 100, 201, kShiftedStart, kShiftedEnd);
  BOOST_TEST(result.priorSCE.empty());
}

//------------------------------------------------------------------------------
BOOST_FIXTURE_TEST_CASE(gap_zero_charge_writes_light_row_only_at_input_position_issue3,
                        ArtServices)
{
  UnreadDetectorProperties const properties;
  detinfo::DetectorPropertiesData const detProp{properties, 0., {}, {}};
  FakeSpaceCharge const sce{pointDependentOffsets};
  FakeGapTool const tool{charges({0.f})};
  std::vector<sim::SimEnergyDeposit> const edeps{makeEdep(1)};
  FakeISCalc calc{{quanta(200., 100.)}};

  auto const result =
    larg4::makeIonAndScintDeposits({true}, edeps, kGapVolume, detProp, sce, &tool, &calc);

  // Original L294 is false; L311-321 writes all photons and no charge at edepi.Start()/End(),
  // without the SCE shift. L325 is false, so there is no charge row.
  BOOST_TEST_REQUIRE(result.deposits.size() == 1u);
  checkRow(result.deposits[0], edeps[0], 100, 0, kStart, kEnd);

  // Original L348-359: the prior-SCE row keeps the full charge.
  BOOST_TEST_REQUIRE(result.priorSCE.size() == 1u);
  checkRow(result.priorSCE[0], edeps[0], 100, 200, kStart, kEnd);
}

//------------------------------------------------------------------------------
BOOST_FIXTURE_TEST_CASE(gap_positive_charge_writes_light_row_then_charge_row_issue2_issue3,
                        ArtServices)
{
  UnreadDetectorProperties const properties;
  detinfo::DetectorPropertiesData const detProp{properties, 0., {}, {}};
  FakeSpaceCharge const sce{pointDependentOffsets};
  FakeGapTool const tool{charges({150.f})};
  std::vector<sim::SimEnergyDeposit> const edeps{makeEdep(1)};
  FakeISCalc calc{{quanta(200., 100.)}};

  auto const result =
    larg4::makeIonAndScintDeposits({true}, edeps, kGapVolume, detProp, sce, &tool, &calc);

  // Original L311-321: light-only row first. L327-341: then the charge-only row, at the
  // tool's start and the equally displaced end. Neither has the SCE shift.
  BOOST_TEST_REQUIRE(result.deposits.size() == 2u);
  checkRow(result.deposits[0], edeps[0], 100, 0, kStart, kEnd);
  checkRow(result.deposits[1], edeps[0], 0, 150, kMovedStart, kMovedEnd);
  // Both rows carry the whole energy (edep_tmp at L314 and L334).
  double const summed = result.deposits[0].Energy() + result.deposits[1].Energy();
  BOOST_TEST(summed == 2. * edeps[0].Energy());

  BOOST_TEST_REQUIRE(result.priorSCE.size() == 1u);
  checkRow(result.priorSCE[0], edeps[0], 100, 200, kStart, kEnd);
}

//------------------------------------------------------------------------------
BOOST_FIXTURE_TEST_CASE(gap_moved_charge_is_truncated_not_rounded_issue4, ArtServices)
{
  UnreadDetectorProperties const properties;
  detinfo::DetectorPropertiesData const detProp{properties, 0., {}, {}};
  FakeSpaceCharge const sce;
  FakeGapTool const tool{charges({7.75f, 0.75f})};
  std::vector<sim::SimEnergyDeposit> const edeps{makeEdep(1), makeEdep(2)};
  FakeISCalc calc{{quanta(20., 100.), quanta(20., 100.)}};

  auto const result =
    larg4::makeIonAndScintDeposits({false}, edeps, kGapVolume, detProp, sce, &tool, &calc);

  // Original L332: the float movedCharge becomes the int electron count, so 7.75 gives 7.
  // L325 tests the float, so 0.75 still writes a charge row, with 0 electrons.
  BOOST_TEST_REQUIRE(result.deposits.size() == 4u);
  checkRow(result.deposits[0], edeps[0], 100, 0, kStart, kEnd);
  checkRow(result.deposits[1], edeps[0], 0, 7, kMovedStart, kMovedEnd);
  checkRow(result.deposits[2], edeps[1], 100, 0, kStart, kEnd);
  checkRow(result.deposits[3], edeps[1], 0, 0, kMovedStart, kMovedEnd);
}

//------------------------------------------------------------------------------
BOOST_FIXTURE_TEST_CASE(zero_electrons_negative_zero_charge_takes_light_only_branch_quirk,
                        ArtServices)
{
  UnreadDetectorProperties const properties;
  detinfo::DetectorPropertiesData const detProp{properties, 0., {}, {}};
  FakeSpaceCharge const sce{pointDependentOffsets};
  // What the DUNE tool returns outside a gap: -1 times the electrons passed in
  // (dunesim v11_02_01d00, GapChargeTransport_tool.cc L197 and L212).
  FakeGapTool const tool{[](std::size_t, float n) { return -1.f * n; }};
  std::vector<sim::SimEnergyDeposit> const edeps{makeEdep(1), makeEdep(2)};
  FakeISCalc calc{{quanta(0., 100.), quanta(10., 100.)}};

  auto const result =
    larg4::makeIonAndScintDeposits({true}, edeps, kGapVolume, detProp, sce, &tool, &calc);

  BOOST_TEST_REQUIRE(tool.calls.size() == 2u);
  BOOST_TEST(tool.calls[0].returned == 0.f);
  BOOST_TEST(std::signbit(tool.calls[0].returned));

  // Deposit 1: original L294, -0.0 < 0 is false, so L311-321 writes the row at the input
  // position (the SCE shift is lost) and L348 writes a prior-SCE row.
  // Deposit 2: -10 < 0, so L296-307 writes the shifted row and no prior-SCE row.
  BOOST_TEST_REQUIRE(result.deposits.size() == 2u);
  checkRow(result.deposits[0], edeps[0], 100, 0, kStart, kEnd);
  checkRow(result.deposits[1], edeps[1], 100, 10, kShiftedStart, kShiftedEnd);
  BOOST_TEST_REQUIRE(result.priorSCE.size() == 1u);
  checkRow(result.priorSCE[0], edeps[0], 100, 0, kStart, kEnd);
}

//------------------------------------------------------------------------------
BOOST_FIXTURE_TEST_CASE(gap_rows_follow_input_order_and_prior_list_skips_negative_issue1,
                        ArtServices)
{
  UnreadDetectorProperties const properties;
  detinfo::DetectorPropertiesData const detProp{properties, 0., {}, {}};
  FakeSpaceCharge const sce;
  FakeGapTool const tool{charges({6.f, -1.f, 0.f})};
  std::vector<sim::SimEnergyDeposit> const edeps{makeEdep(3), makeEdep(1), makeEdep(2)};
  FakeISCalc calc{{quanta(10., 20.), quanta(30., 40.), quanta(50., 60.)}};

  auto const result =
    larg4::makeIonAndScintDeposits({true}, edeps, kGapVolume, detProp, sce, &tool, &calc);

  std::vector<int> const order{3, 1, 2};
  BOOST_TEST(calc.trackIDs == order, boost::test_tools::per_element());
  BOOST_TEST(tool.volumeCalls == 3u);
  BOOST_TEST(tool.maxGapCalls == 0u);

  // Original L237: deposit order. Deposit 3 gives L311 then L331, deposit 1 gives L296,
  // deposit 2 gives L311 only.
  BOOST_TEST_REQUIRE(result.deposits.size() == 4u);
  checkRow(result.deposits[0], edeps[0], 20, 0, kStart, kEnd);
  checkRow(result.deposits[1], edeps[0], 0, 6, kMovedStart, kMovedEnd);
  checkRow(result.deposits[2], edeps[1], 40, 30, kStart, kEnd);
  checkRow(result.deposits[3], edeps[2], 60, 0, kStart, kEnd);

  // Original L307: deposit 1 has no prior-SCE row, so the two lists are not aligned.
  BOOST_TEST_REQUIRE(result.priorSCE.size() == 2u);
  checkRow(result.priorSCE[0], edeps[0], 20, 10, kStart, kEnd);
  checkRow(result.priorSCE[1], edeps[2], 60, 50, kStart, kEnd);
}

//------------------------------------------------------------------------------
BOOST_FIXTURE_TEST_CASE(save_prior_sce_off_leaves_prior_list_empty_in_every_gap_branch,
                        ArtServices)
{
  UnreadDetectorProperties const properties;
  detinfo::DetectorPropertiesData const detProp{properties, 0., {}, {}};
  FakeSpaceCharge const sce{pointDependentOffsets};
  FakeGapTool const tool{charges({6.f, -1.f, 0.f})};
  std::vector<sim::SimEnergyDeposit> const edeps{makeEdep(1), makeEdep(2), makeEdep(3)};
  FakeISCalc calc{{quanta(10., 20.), quanta(30., 40.), quanta(50., 60.)}};

  auto const result =
    larg4::makeIonAndScintDeposits({false}, edeps, kGapVolume, detProp, sce, &tool, &calc);

  // Original L348: nothing is written to the second list. The main list is as with it on.
  BOOST_TEST(result.priorSCE.empty());
  BOOST_TEST_REQUIRE(result.deposits.size() == 4u);
  checkRow(result.deposits[0], edeps[0], 20, 0, kStart, kEnd);
  checkRow(result.deposits[1], edeps[0], 0, 6, kMovedStart, kMovedEnd);
  checkRow(result.deposits[2], edeps[1], 40, 30, kShiftedStart, kShiftedEnd);
  checkRow(result.deposits[3], edeps[2], 60, 0, kStart, kEnd);
}
