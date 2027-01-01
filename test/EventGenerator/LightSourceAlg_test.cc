/**
 * @file   test/EventGenerator/LightSourceAlg_test.cc
 * @brief  Characterization tests for larsim/EventGenerator/LightSourceAlg.
 *
 * These tests record what `evgen::LightSource` does at larsim v11_01_02; they do
 * not judge it. "L<n>" in a comment is a line of
 * `larsim/EventGenerator/LightSource_module.cc` at that tag.
 *
 * Expected random values never come from the code under test: a second engine
 * with the same seed repeats the CLHEP calls of the original loop, and both
 * engines must end at the same point. Values are compared exactly, because both
 * sides do the same arithmetic on the same numbers.
 */

#define BOOST_TEST_MODULE (LightSourceAlg_test)
#include "boost/test/unit_test.hpp"

#include "larsim/EventGenerator/LightSourceAlg.h"

#include "CLHEP/Random/JamesRandom.h"
#include "CLHEP/Random/RandFlat.h"
#include "CLHEP/Random/RandGaussQ.h"

#include "TGeoManager.h"
#include "TGeoMaterial.h"
#include "TGeoMatrix.h"
#include "TGeoMedium.h"
#include "TGeoNavigator.h"
#include "TGeoVolume.h"
#include "TLorentzVector.h"

#include <cmath>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

  constexpr long kSeed = 2001;

  // ---------------------------------------------------------------------------
  // Geometry made here; no service is used. All lengths in cm.
  //   world: "Air",   |x|, |y|, |z| < 100
  //   argon: "LAr",   -60 < x < -40, |y| < 20, |z| < 30
  //   steel: "STEEL",  40 < x <  60, |y| < 20, |z| < 30
  TGeoManager* makeGeometry()
  {
    TGeoManager::SetVerboseLevel(0);
    auto* manager = new TGeoManager("lightsource_test", "LightSource test geometry");
    auto* air = new TGeoMedium("Air", 1, new TGeoMaterial("Air", 14.61, 7.3, 1.205e-3));
    auto* argon = new TGeoMedium("LAr", 2, new TGeoMaterial("LAr", 39.95, 18., 1.396));
    auto* steel = new TGeoMedium("STEEL", 3, new TGeoMaterial("STEEL", 55.85, 26., 7.87));
    TGeoVolume* world = manager->MakeBox("world", air, 100., 100., 100.);
    manager->SetTopVolume(world);
    world->AddNode(
      manager->MakeBox("argonBox", argon, 10., 20., 30.), 1, new TGeoTranslation(-50., 0., 0.));
    world->AddNode(
      manager->MakeBox("steelBox", steel, 10., 20., 30.), 1, new TGeoTranslation(50., 0., 0.));
    manager->CloseGeometry();
    return manager;
  }

  // ROOT deletes the previous geometry when a new one is made, so make only one.
  TGeoManager* geometry()
  {
    static TGeoManager* const manager = makeGeometry();
    return manager;
  }

  bool inArgon(double x, double y, double z)
  {
    return x > -60. && x < -40. && std::abs(y) < 20. && std::abs(z) < 30.;
  }

  bool acceptAll(double, double, double)
  {
    return true;
  }

  // ---------------------------------------------------------------------------
  evgen::LightSourceParameters makeSource(double x, double y, double z, int n)
  {
    evgen::LightSourceParameters source;
    source.center = {x, y, z};
    source.pointSource = false;
    source.t = 12.5;
    source.sigmaX = 10.;
    source.sigmaY = 5.;
    source.sigmaZ = 4.;
    source.sigmaT = 3.;
    source.p = 9.7;
    source.sigmaP = 0.25;
    source.n = n;
    return source;
  }

  struct Photon {
    double x, y, z, t, px, py, pz, e;
  };

  struct Expected {
    std::vector<Photon> photons;
    unsigned long long int tries;
  };

  // L506-L512. The four-vector is built in one expression, as in the original,
  // so that the compiler treats sin and cos of phi as it does in the library.
  TLorentzVector originalMomentum(double p, double costh, double phi)
  {
    double const sinth = std::sqrt(1.0 - costh * costh); // L507
    return TLorentzVector(p * sinth * cos(phi), p * sinth * sin(phi), p * costh, p); // L512
  }

  // The CLHEP calls of the original loop, L457-L512, in the original order.
  // `nMax` (L465) is worked out by hand in each test and passed in.
  // `accept` stands for `filter.accept()` (L490), known from the box bounds.
  template <typename Accept>
  Expected originalLoop(CLHEP::HepRandomEngine& engine,
                        evgen::LightSourceDistributions const& dist,
                        evgen::LightSourceParameters const& src,
                        unsigned long long int nMax,
                        Accept accept)
  {
    CLHEP::RandFlat flat(engine, -1.0, 1.0); // L457
    CLHEP::RandGaussQ gauss(engine);         // L458

    Expected result{{}, 0ULL};
    while (static_cast<int>(result.photons.size()) < src.n) { // L467
      if (result.tries >= nMax) break;                        // L468

      // L471-L472; kGAUS is 1 (L184), any other value takes the uniform branch
      double const p = 1e-9 * ((dist.pDist == 1) ? gauss.fire(src.p, src.sigmaP) :
                                                   src.p + src.sigmaP * flat.fire());

      ++result.tries; // L475
      double x = src.center.X();
      double y = src.center.Y();
      double z = src.center.Z();
      if (!src.pointSource) { // L477
        if (dist.posDist == 1) { // L479-L482: x, then y, then z
          x = gauss.fire(src.center.X(), src.sigmaX);
          y = gauss.fire(src.center.Y(), src.sigmaY);
          z = gauss.fire(src.center.Z(), src.sigmaZ);
        }
        else { // L485-L487
          x = src.center.X() + src.sigmaX * flat.fire();
          y = src.center.Y() + src.sigmaY * flat.fire();
          z = src.center.Z() + src.sigmaZ * flat.fire();
        }
        if (!accept(x, y, z)) continue; // L490
      }

      double t; // L494-L498
      if (dist.tDist == 1) { t = gauss.fire(src.t, src.sigmaT); }
      else {
        t = src.t + src.sigmaT * flat.fire();
      }

      double const costh = flat.fire();          // L506
      double const phi = 2 * M_PI * flat.fire(); // L508

      TLorentzVector const mom = originalMomentum(p, costh, phi);
      result.photons.push_back({x, y, z, t, mom.Px(), mom.Py(), mom.Pz(), mom.E()});
    }
    return result;
  }

  void checkPhotons(evgen::LightSourceSample const& sample, Expected const& expected)
  {
    BOOST_TEST(sample.tries == expected.tries);
    BOOST_TEST(sample.truth.Origin() == simb::kSingleParticle); // L463
    BOOST_TEST_REQUIRE(sample.truth.NParticles() == static_cast<int>(expected.photons.size()));
    for (int i = 0; i < sample.truth.NParticles(); ++i) {
      BOOST_TEST_CONTEXT("particle " << i)
      {
        simb::MCParticle const& part = sample.truth.GetParticle(i);
        Photon const& photon = expected.photons[i];
        BOOST_TEST(part.TrackId() == -(i + 1)); // L514-L515, stored order (L524)
        BOOST_TEST_REQUIRE(part.NumberTrajectoryPoints() == 1u); // L520
        BOOST_TEST(part.Vx() == photon.x);
        BOOST_TEST(part.Vy() == photon.y);
        BOOST_TEST(part.Vz() == photon.z);
        BOOST_TEST(part.T() == photon.t);
        BOOST_TEST(part.Px() == photon.px);
        BOOST_TEST(part.Py() == photon.py);
        BOOST_TEST(part.Pz() == photon.pz);
        BOOST_TEST(part.E() == photon.e);
      }
    }
  }

  // The next draws agree only if both engines made the same number of draws.
  void checkSameEnginePosition(CLHEP::HepRandomEngine& engine, CLHEP::HepRandomEngine& reference)
  {
    for (int i = 0; i < 4; ++i)
      BOOST_TEST(engine.flat() == reference.flat());
  }

  // Runs the code under test and the original sequence from the same seed.
  template <typename Accept>
  evgen::LightSourceSample checkAgainstOriginal(evgen::LightSourceDistributions const& dist,
                                                evgen::LightSourceParameters const& source,
                                                double nMaxFactor,
                                                unsigned long long int nMax,
                                                std::set<std::string> const& materials,
                                                Accept accept)
  {
    CLHEP::HepJamesRandom engine(kSeed);
    CLHEP::HepJamesRandom reference(kSeed);
    evgen::MaterialPointFilter filter(geometry(), materials);

    evgen::LightSourceSample sample =
      evgen::sampleLightSource(dist, source, nMaxFactor, filter, engine);
    Expected const expected = originalLoop(reference, dist, source, nMax, accept);

    checkPhotons(sample, expected);
    checkSameEnginePosition(engine, reference);
    return sample;
  }

  // ---------------------------------------------------------------------------
  // A source with every member set to a value that no test line contains.
  evgen::LightSourceParameters sentinelSource()
  {
    evgen::LightSourceParameters source;
    source.center = {-1., -2., -3.};
    source.pointSource = true;
    source.t = -4.;
    source.sigmaX = -5.;
    source.sigmaY = -6.;
    source.sigmaZ = -7.;
    source.sigmaT = -8.;
    source.p = -9.;
    source.sigmaP = -10.;
    source.n = -11;
    return source;
  }

  // Everything that a line holds after x y z.
  void checkAfterCenter(evgen::LightSourceParameters const& source,
                        double t,
                        double sigmaX,
                        double sigmaY,
                        double sigmaZ,
                        double sigmaT,
                        double p,
                        double sigmaP,
                        int n)
  {
    BOOST_TEST(source.t == t);
    BOOST_TEST(source.sigmaX == sigmaX);
    BOOST_TEST(source.sigmaY == sigmaY);
    BOOST_TEST(source.sigmaZ == sigmaZ);
    BOOST_TEST(source.sigmaT == sigmaT);
    BOOST_TEST(source.p == p);
    BOOST_TEST(source.sigmaP == sigmaP);
    BOOST_TEST(source.n == n);
  }

  void checkCenter(evgen::LightSourceParameters const& source, double x, double y, double z)
  {
    BOOST_TEST(source.center.X() == x);
    BOOST_TEST(source.center.Y() == y);
    BOOST_TEST(source.center.Z() == z);
  }

} // local namespace

// =============================================================================
// Random draws
// =============================================================================
BOOST_AUTO_TEST_CASE(one_uniform_photon_is_seven_draws_in_fixed_order)
{
  std::set<std::string> const noMaterials;
  evgen::MaterialPointFilter filter(geometry(), noMaterials);
  evgen::LightSourceParameters const source = makeSource(1., 2., 3., 1);
  CLHEP::HepJamesRandom engine(kSeed);
  CLHEP::HepJamesRandom reference(kSeed);

  auto const sample = evgen::sampleLightSource({0, 0, 0}, source, 100., filter, engine);

  // RandFlat(engine, -1, 1).fire() is (1 - -1) * engine.flat() + -1 (L457)
  double u[7];
  for (double& value : u)
    value = 2.0 * reference.flat() + (-1.0);

  double const p = 1e-9 * (9.7 + 0.25 * u[0]); // L472: first draw, momentum
  TLorentzVector const mom = originalMomentum(p, u[5], 2 * M_PI * u[6]); // L506-L512

  BOOST_TEST(sample.tries == 1ull);
  BOOST_TEST_REQUIRE(sample.truth.NParticles() == 1);
  simb::MCParticle const& part = sample.truth.GetParticle(0);
  BOOST_TEST(part.Vx() == 1. + 10. * u[1]); // L485
  BOOST_TEST(part.Vy() == 2. + 5. * u[2]);  // L486
  BOOST_TEST(part.Vz() == 3. + 4. * u[3]);  // L487
  BOOST_TEST(part.T() == 12.5 + 3. * u[4]); // L497
  BOOST_TEST(part.Px() == mom.Px()); // L512
  BOOST_TEST(part.Py() == mom.Py());
  BOOST_TEST(part.Pz() == mom.Pz()); // p * u[5]: the sixth draw is cos(theta)
  BOOST_TEST(part.E() == p);
  checkSameEnginePosition(engine, reference);
}

BOOST_AUTO_TEST_CASE(every_combination_of_uniform_and_gaussian_draws)
{
  // L472, L479-L488, L495-L498: the three flags act independently.
  // n = 5, NMaxFactor = 100: nMax = 500 (L465); nothing is rejected, so 5 tries.
  for (int posDist : {0, 1}) {
    for (int tDist : {0, 1}) {
      for (int pDist : {0, 1}) {
        BOOST_TEST_CONTEXT("posDist " << posDist << " tDist " << tDist << " pDist " << pDist)
        {
          auto const sample = checkAgainstOriginal(
            {posDist, tDist, pDist}, makeSource(1., 2., 3., 5), 100., 500ULL, {}, acceptAll);
          BOOST_TEST(sample.truth.NParticles() == 5);
          BOOST_TEST(sample.tries == 5ull);
        }
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(distribution_flags_other_than_one_are_uniform_quirk)
{
  // L472, L479, L495 compare only with kGAUS = 1: 2, -1 and 7 are not errors.
  checkAgainstOriginal({2, -1, 7}, makeSource(1., 2., 3., 4), 100., 400ULL, {}, acceptAll);
}

BOOST_AUTO_TEST_CASE(zero_widths_give_the_central_values_and_still_draw)
{
  // L472, L480-L497: a width of 0 multiplies a draw that is still made.
  for (int dist : {0, 1}) {
    BOOST_TEST_CONTEXT("distribution " << dist)
    {
      evgen::LightSourceParameters source = makeSource(1., 2., 3., 3);
      source.sigmaX = source.sigmaY = source.sigmaZ = source.sigmaT = source.sigmaP = 0.;

      auto const sample =
        checkAgainstOriginal({dist, dist, dist}, source, 100., 300ULL, {}, acceptAll);

      BOOST_TEST_REQUIRE(sample.truth.NParticles() == 3);
      for (int i = 0; i < 3; ++i) {
        simb::MCParticle const& part = sample.truth.GetParticle(i);
        BOOST_TEST(part.Vx() == 1.);
        BOOST_TEST(part.Vy() == 2.);
        BOOST_TEST(part.Vz() == 3.);
        BOOST_TEST(part.T() == 12.5);
        BOOST_TEST(part.E() == 1e-9 * 9.7); // L471-L472: eV to GeV
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(point_source_draws_no_position)
{
  // L475-L477: a try is counted, x is the centre, and only momentum (L472),
  // time (L495-L497), cos(theta) (L506) and phi (L508) are drawn.
  for (int posDist : {0, 1}) {
    for (int other : {0, 1}) {
      BOOST_TEST_CONTEXT("posDist " << posDist << " tDist and pDist " << other)
      {
        evgen::LightSourceParameters source = makeSource(1., 2., 3., 4);
        source.pointSource = true;

        auto const sample =
          checkAgainstOriginal({posDist, other, other}, source, 100., 400ULL, {}, acceptAll);

        BOOST_TEST(sample.tries == 4ull);
        BOOST_TEST_REQUIRE(sample.truth.NParticles() == 4);
        for (int i = 0; i < 4; ++i) {
          BOOST_TEST(sample.truth.GetParticle(i).Vx() == 1.);
          BOOST_TEST(sample.truth.GetParticle(i).Vy() == 2.);
          BOOST_TEST(sample.truth.GetParticle(i).Vz() == 3.);
        }
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(consecutive_calls_continue_the_engine_sequence)
{
  // L457-L458 build new distributions per event on the same engine; L514 starts
  // again at -1 because each event has a new MCTruth (L462).
  std::set<std::string> const noMaterials;
  evgen::MaterialPointFilter filter(geometry(), noMaterials);
  evgen::LightSourceDistributions const dist{1, 0, 1};
  evgen::LightSourceParameters const source = makeSource(1., 2., 3., 3);
  CLHEP::HepJamesRandom engine(kSeed);
  CLHEP::HepJamesRandom reference(kSeed);

  for (int event = 0; event < 3; ++event) {
    BOOST_TEST_CONTEXT("event " << event)
    {
      auto const sample = evgen::sampleLightSource(dist, source, 100., filter, engine);
      checkPhotons(sample, originalLoop(reference, dist, source, 300ULL, acceptAll));
    }
  }
  checkSameEnginePosition(engine, reference);
}

// =============================================================================
// Particle content
// =============================================================================
BOOST_AUTO_TEST_CASE(particles_are_primary_optical_photons)
{
  std::set<std::string> const noMaterials;
  evgen::MaterialPointFilter filter(geometry(), noMaterials);
  CLHEP::HepJamesRandom engine(kSeed);

  auto const sample =
    evgen::sampleLightSource({0, 0, 1}, makeSource(1., 2., 3., 6), 100., filter, engine);

  BOOST_TEST(sample.truth.Origin() == simb::kSingleParticle); // L463
  BOOST_TEST(!sample.truth.NeutrinoSet());                    // never set
  BOOST_TEST(sample.tries == 6ull);
  BOOST_TEST_REQUIRE(sample.truth.NParticles() == 6);
  for (int i = 0; i < 6; ++i) {
    BOOST_TEST_CONTEXT("particle " << i)
    {
      simb::MCParticle const& part = sample.truth.GetParticle(i);
      BOOST_TEST(part.TrackId() == -(i + 1)); // L514-L515
      BOOST_TEST(part.PdgCode() == 0);        // L517
      BOOST_TEST(part.Process() == "primary"); // L516, L519
      BOOST_TEST(part.EndProcess() == "");
      // L519 gives only three arguments: MCParticle's defaults apply, and the
      // mass of PDG 0 ("Rootino") comes from the ROOT particle table.
      BOOST_TEST(part.Mother() == -1);
      BOOST_TEST(part.StatusCode() == 1);
      BOOST_TEST(part.Mass() == 0.);
      BOOST_TEST(part.NumberDaughters() == 0);
      BOOST_TEST(part.NumberTrajectoryPoints() == 1u); // L520
      // L512: E is p itself and the momentum has length |p|. The length is
      // recomputed here from rounded squares, hence the tolerance.
      double const length =
        std::sqrt(part.Px() * part.Px() + part.Py() * part.Py() + part.Pz() * part.Pz());
      BOOST_TEST(length == std::abs(part.E()), boost::test_tools::tolerance(1e-12));
      BOOST_TEST(part.E() > 0.);
      BOOST_TEST(part.E() < 2e-8); // about 9.7 eV written in GeV (L472)
    }
  }
}

BOOST_AUTO_TEST_CASE(negative_momentum_gives_negative_energy_quirk)
{
  // L471-L512 never check the sign of p: E = p and each component is times p.
  evgen::LightSourceParameters source = makeSource(1., 2., 3., 2);
  source.p = -3.;
  source.sigmaP = 0.;

  auto const sample = checkAgainstOriginal({0, 0, 0}, source, 100., 200ULL, {}, acceptAll);

  BOOST_TEST_REQUIRE(sample.truth.NParticles() == 2);
  BOOST_TEST(sample.truth.GetParticle(0).E() == 1e-9 * -3.);
  BOOST_TEST(sample.truth.GetParticle(1).E() == 1e-9 * -3.);
}

// =============================================================================
// Rejected points and the try limit
// =============================================================================
BOOST_AUTO_TEST_CASE(rejected_point_draws_momentum_and_position_only)
{
  // L472 and L480-L487 come before the `continue` at L490; L495-L508 after it.
  // The source is inside the steel box, far from the argon (10 sigma for the
  // Gaussian). n = 3, NMaxFactor = 4: nMax = 12.
  for (int posDist : {0, 1}) {
    for (int pDist : {0, 1}) {
      BOOST_TEST_CONTEXT("posDist " << posDist << " pDist " << pDist)
      {
        evgen::LightSourceParameters source = makeSource(50., 0., 0., 3);
        source.sigmaX = source.sigmaY = source.sigmaZ = 9.;

        auto const sample =
          checkAgainstOriginal({posDist, 0, pDist}, source, 4., 12ULL, {"LAr"}, inArgon);

        BOOST_TEST(sample.truth.NParticles() == 0);
        BOOST_TEST(sample.tries == 12ull);

        // The same, counted by hand: 12 tries of 1 momentum + 3 position draws.
        std::set<std::string> const argonOnly{"LAr"};
        evgen::MaterialPointFilter filter(geometry(), argonOnly);
        CLHEP::HepJamesRandom engine(kSeed);
        CLHEP::HepJamesRandom reference(kSeed);
        evgen::sampleLightSource({posDist, 0, pDist}, source, 4., filter, engine);
        for (int i = 0; i < 12 * 4; ++i)
          reference.flat();
        checkSameEnginePosition(engine, reference);
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(accepted_and_rejected_points_keep_the_original_sequence)
{
  // The source is centred on the face x = -40 of the argon box, so about half of
  // the points are rejected (L490). n = 20, NMaxFactor = 100: nMax = 2000.
  // Track IDs count accepted photons only (L514).
  for (int posDist : {0, 1}) {
    for (int tDist : {0, 1}) {
      BOOST_TEST_CONTEXT("posDist " << posDist << " tDist " << tDist)
      {
        auto const sample = checkAgainstOriginal(
          {posDist, tDist, 1}, makeSource(-40., 0., 0., 20), 100., 2000ULL, {"LAr"}, inArgon);

        BOOST_TEST(sample.truth.NParticles() == 20);
        BOOST_TEST(sample.tries > 20ull); // the case would be empty otherwise
        for (int i = 0; i < sample.truth.NParticles(); ++i)
          BOOST_TEST(sample.truth.GetParticle(i).Vx() < -40.);
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(try_limit_stops_with_fewer_photons_than_requested)
{
  // L465-L468: as above with NMaxFactor = 1, so nMax = 20 and the loop stops
  // after 20 tries with only the accepted photons.
  auto const sample = checkAgainstOriginal(
    {0, 0, 0}, makeSource(-40., 0., 0., 20), 1., 20ULL, {"LAr"}, inArgon);

  BOOST_TEST(sample.tries == 20ull);
  BOOST_TEST(sample.truth.NParticles() > 0);
  BOOST_TEST(sample.truth.NParticles() < 20);
}

BOOST_AUTO_TEST_CASE(try_limit_is_n_times_factor_truncated)
{
  // L465 converts double(n) * factor to an integer, dropping the fraction.
  // Every point is rejected, so `tries` shows the limit itself (L468).
  struct Limit {
    double factor;
    unsigned long long int nMax;
  };
  // 3 * 1.5 = 4.5, 3 * 2.9 = 8.7, 3 * 1 = 3, 3 * 0.5 = 1.5
  for (Limit const limit : {Limit{1.5, 4}, Limit{2.9, 8}, Limit{1.0, 3}, Limit{0.5, 1}}) {
    BOOST_TEST_CONTEXT("factor " << limit.factor)
    {
      auto const sample = checkAgainstOriginal(
        {0, 0, 0}, makeSource(50., 0., 0., 3), limit.factor, limit.nMax, {"LAr"}, inArgon);

      BOOST_TEST(sample.tries == limit.nMax);
      BOOST_TEST(sample.truth.NParticles() == 0);
    }
  }
}

BOOST_AUTO_TEST_CASE(try_limit_applies_when_every_point_is_accepted)
{
  // L465: 5 * 0.5 = 2.5 gives nMax = 2, so two photons of five.
  auto const truncated =
    checkAgainstOriginal({0, 0, 0}, makeSource(1., 2., 3., 5), 0.5, 2ULL, {}, acceptAll);
  BOOST_TEST(truncated.tries == 2ull);
  BOOST_TEST(truncated.truth.NParticles() == 2);

  // L465-L468: 3 * 1 = 3, the last allowed try still gives a photon.
  auto const exact =
    checkAgainstOriginal({0, 0, 0}, makeSource(1., 2., 3., 3), 1., 3ULL, {}, acceptAll);
  BOOST_TEST(exact.tries == 3ull);
  BOOST_TEST(exact.truth.NParticles() == 3);
}

BOOST_AUTO_TEST_CASE(zero_tries_draw_nothing)
{
  // L465-L468: n = 0 never enters the loop; 5 * 0 = 0 and 3 * 0.3 = 0.9 both
  // give nMax = 0, which breaks before the momentum draw at L471.
  struct Request {
    int n;
    double factor;
  };
  for (Request const request : {Request{0, 100.}, Request{5, 0.}, Request{3, 0.3}}) {
    BOOST_TEST_CONTEXT("n " << request.n << " factor " << request.factor)
    {
      std::set<std::string> const noMaterials;
      evgen::MaterialPointFilter filter(geometry(), noMaterials);
      CLHEP::HepJamesRandom engine(kSeed);
      CLHEP::HepJamesRandom untouched(kSeed);

      auto const sample = evgen::sampleLightSource(
        {1, 1, 1}, makeSource(1., 2., 3., request.n), request.factor, filter, engine);

      BOOST_TEST(sample.tries == 0ull);
      BOOST_TEST(sample.truth.NParticles() == 0);
      BOOST_TEST(sample.truth.Origin() == simb::kSingleParticle);
      checkSameEnginePosition(engine, untouched);
    }
  }
}

BOOST_AUTO_TEST_CASE(point_source_skips_the_material_filter_issue10)
{
  // L477 bypasses the `filter.accept()` of L490: the source is in steel, only
  // argon is selected, and all photons are made.
  evgen::LightSourceParameters source = makeSource(50., 0., 0., 3);
  source.pointSource = true;

  auto const sample = checkAgainstOriginal({0, 0, 0}, source, 100., 300ULL, {"LAr"}, inArgon);

  BOOST_TEST(sample.tries == 3ull);
  BOOST_TEST_REQUIRE(sample.truth.NParticles() == 3);
  BOOST_TEST(sample.truth.GetParticle(0).Vx() == 50.);
}

// =============================================================================
// Material filter
// =============================================================================
BOOST_AUTO_TEST_CASE(empty_selection_accepts_every_point)
{
  std::set<std::string> const noMaterials;
  evgen::MaterialPointFilter filter(geometry(), noMaterials);

  // L601: true before the geometry is looked at.
  BOOST_TEST(filter.accept({-50., 0., 0.}));  // argon
  BOOST_TEST(filter.accept({50., 0., 0.}));   // steel
  BOOST_TEST(filter.accept({0., 0., 0.}));    // air
  BOOST_TEST(filter.accept({500., 0., 0.}));  // outside the world
}

BOOST_AUTO_TEST_CASE(selection_accepts_only_points_in_the_named_material)
{
  std::set<std::string> const argonOnly{"LAr"};
  evgen::MaterialPointFilter filter(geometry(), argonOnly);

  // L594-L595, L605
  BOOST_TEST(filter.accept({-50., 0., 0.}));
  BOOST_TEST(!filter.accept({50., 0., 0.}));
  BOOST_TEST(!filter.accept({0., 0., 0.}));
  BOOST_TEST(!filter.accept({500., 0., 0.})); // no node: material is null
  BOOST_TEST(filter.accept({-59., 19., -29.})); // still works after being outside
  BOOST_TEST(filter({-41., -19., 29.}));        // operator() (L151) is accept()
  BOOST_TEST(!filter({-39., 0., 0.}));
}

BOOST_AUTO_TEST_CASE(selection_can_name_several_materials_including_the_world)
{
  std::set<std::string> const two{"Air", "STEEL"};
  evgen::MaterialPointFilter filter(geometry(), two);

  // L605: any name in the set is accepted.
  BOOST_TEST(filter.accept({50., 0., 0.}));
  BOOST_TEST(filter.accept({0., 0., 0.}));
  BOOST_TEST(!filter.accept({-50., 0., 0.}));
  BOOST_TEST(!filter.accept({500., 0., 0.}));
}

BOOST_AUTO_TEST_CASE(material_name_with_trailing_space_selects_nothing_quirk)
{
  // The module's check (L558) asks TGeoManager::GetMaterial, which strips
  // trailing blanks, so "LAr " passes it. L605 compares the exact strings.
  BOOST_CHECK(geometry()->GetMaterial("LAr ") != nullptr);

  std::set<std::string> const padded{"LAr "};
  evgen::MaterialPointFilter filter(geometry(), padded);
  BOOST_TEST(!filter.accept({-50., 0., 0.}));
}

BOOST_AUTO_TEST_CASE(filter_adds_one_navigator_and_removes_it)
{
  auto const navigators = [] {
    auto const* list = geometry()->GetListOfNavigators();
    return list ? list->GetEntries() : 0;
  };
  auto const before = navigators();
  {
    std::set<std::string> const argonOnly{"LAr"};
    evgen::MaterialPointFilter filter(geometry(), argonOnly);
    BOOST_TEST(navigators() == before + 1); // L577
  }
  BOOST_TEST(navigators() == before); // L587
}

// =============================================================================
// Steering file lines: x y z t dx dy dz dt p dp n
// =============================================================================
BOOST_AUTO_TEST_CASE(good_line_sets_every_value_but_point_source)
{
  // L612-L614 read in this order; L619 returns true. The line does not hold
  // fPointSource, which keeps whatever it was.
  for (bool pointSource : {false, true}) {
    std::istringstream input("1.5 -2.5 3.5 4.5 5.5 6.5 7.5 8.5 9.5 0.5 42\n");
    evgen::LightSourceParameters source = sentinelSource();
    source.pointSource = pointSource;

    BOOST_TEST(evgen::readLightSourceParameters(input, source));

    checkCenter(source, 1.5, -2.5, 3.5);
    checkAfterCenter(source, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 0.5, 42);
    BOOST_TEST(source.pointSource == pointSource);
  }
}

BOOST_AUTO_TEST_CASE(consecutive_lines_are_read_in_order_until_the_end)
{
  std::istringstream input("1 2 3 4 5 6 7 8 9 10 11\n"
                           "21 22 23 24 25 26 27 28 29 30 31\n");
  evgen::LightSourceParameters source = sentinelSource();

  BOOST_TEST(evgen::readLightSourceParameters(input, source));
  checkCenter(source, 1., 2., 3.);
  checkAfterCenter(source, 4., 5., 6., 7., 8., 9., 10., 11);

  BOOST_TEST(evgen::readLightSourceParameters(input, source));
  checkCenter(source, 21., 22., 23.);
  checkAfterCenter(source, 24., 25., 26., 27., 28., 29., 30., 31);

  // Nothing left: no value is read (L615). The centre is not checked: L614
  // assigns it from three variables that were never set.
  BOOST_TEST(!evgen::readLightSourceParameters(input, source));
  checkAfterCenter(source, 24., 25., 26., 27., 28., 29., 30., 31);
  BOOST_TEST(source.pointSource);
}

BOOST_AUTO_TEST_CASE(rest_of_a_line_is_discarded)
{
  // L617-L618
  std::istringstream input("1 2 3 4 5 6 7 8 9 10 11 99 98 a comment\n"
                           "21 22 23 24 25 26 27 28 29 30 31\n");
  evgen::LightSourceParameters source = sentinelSource();

  BOOST_TEST(evgen::readLightSourceParameters(input, source));
  checkAfterCenter(source, 4., 5., 6., 7., 8., 9., 10., 11);

  BOOST_TEST(evgen::readLightSourceParameters(input, source));
  checkCenter(source, 21., 22., 23.);
  checkAfterCenter(source, 24., 25., 26., 27., 28., 29., 30., 31);
}

BOOST_AUTO_TEST_CASE(fractional_photon_count_is_truncated_quirk)
{
  // L613 reads an int: it stops at ".", and L618 discards ".9".
  std::istringstream input("1 2 3 4 5 6 7 8 9 10 11.9\n"
                           "21 22 23 24 25 26 27 28 29 30 31\n");
  evgen::LightSourceParameters source = sentinelSource();

  BOOST_TEST(evgen::readLightSourceParameters(input, source));
  BOOST_TEST(source.n == 11);
  BOOST_TEST(evgen::readLightSourceParameters(input, source));
  checkCenter(source, 21., 22., 23.);
}

BOOST_AUTO_TEST_CASE(short_line_takes_values_from_the_next_line_quirk)
{
  // L612-L613: >> skips newlines like any other blank. The first line has ten
  // values, so n is the first value of the second, whose rest L618 discards.
  std::istringstream input("1 2 3 4 5 6 7 8 9 10\n"
                           "11 12 13 14 15 16 17 18 19 20 21\n"
                           "31 32 33 34 35 36 37 38 39 40 41\n");
  evgen::LightSourceParameters source = sentinelSource();

  BOOST_TEST(evgen::readLightSourceParameters(input, source));
  checkCenter(source, 1., 2., 3.);
  checkAfterCenter(source, 4., 5., 6., 7., 8., 9., 10., 11);

  BOOST_TEST(evgen::readLightSourceParameters(input, source));
  checkCenter(source, 31., 32., 33.);
  BOOST_TEST(source.n == 41);
}

BOOST_AUTO_TEST_CASE(blank_lines_before_a_line_are_skipped)
{
  // L612: leading blank lines are blanks to >>.
  std::istringstream input("\n  \n1 2 3 4 5 6 7 8 9 10 11\n\n");
  evgen::LightSourceParameters source = sentinelSource();

  BOOST_TEST(evgen::readLightSourceParameters(input, source));
  checkAfterCenter(source, 4., 5., 6., 7., 8., 9., 10., 11);
  // Only a blank line is left: nothing is read.
  BOOST_TEST(!evgen::readLightSourceParameters(input, source));
  checkAfterCenter(source, 4., 5., 6., 7., 8., 9., 10., 11);
}

BOOST_AUTO_TEST_CASE(last_line_without_newline_is_read_then_rejected_issue4)
{
  // Reading 11 reaches the end of the stream, so good() is false (L615),
  // although every value has been stored (L612-L614).
  std::istringstream input("1 2 3 4 5 6 7 8 9 10 11");
  evgen::LightSourceParameters source = sentinelSource();

  BOOST_TEST(!evgen::readLightSourceParameters(input, source));
  checkCenter(source, 1., 2., 3.);
  checkAfterCenter(source, 4., 5., 6., 7., 8., 9., 10., 11);
}

BOOST_AUTO_TEST_CASE(last_line_with_trailing_blank_and_no_newline_is_accepted)
{
  // 11 ends at the blank, so L615 passes; L618 may then reach the end.
  std::istringstream input("1 2 3 4 5 6 7 8 9 10 11 ");
  evgen::LightSourceParameters source = sentinelSource();

  BOOST_TEST(evgen::readLightSourceParameters(input, source));
  checkAfterCenter(source, 4., 5., 6., 7., 8., 9., 10., 11);
}

BOOST_AUTO_TEST_CASE(malformed_field_is_zeroed_and_later_fields_are_kept_issue7)
{
  // L612-L615: since C++11, >> stores 0 in a numeric field it cannot parse and
  // fails the stream, after which nothing else is stored.

  // third field (z)
  {
    std::istringstream input("-100 -50 abc 10 1 1 1 0 9.7 0.0 300\n");
    evgen::LightSourceParameters source = sentinelSource();
    BOOST_TEST(!evgen::readLightSourceParameters(input, source));
    checkCenter(source, -100., -50., 0.); // L614 is before the test at L615
    checkAfterCenter(source, -4., -5., -6., -7., -8., -9., -10., -11);
    BOOST_TEST(source.pointSource);
  }
  // fifth field (dx)
  {
    std::istringstream input("1 2 3 4 abc 6 7 8 9 10 11\n");
    evgen::LightSourceParameters source = sentinelSource();
    BOOST_TEST(!evgen::readLightSourceParameters(input, source));
    checkCenter(source, 1., 2., 3.);
    checkAfterCenter(source, 4., 0., -6., -7., -8., -9., -10., -11);
  }
  // last field (n)
  {
    std::istringstream input("1 2 3 4 5 6 7 8 9 10 abc\n");
    evgen::LightSourceParameters source = sentinelSource();
    BOOST_TEST(!evgen::readLightSourceParameters(input, source));
    checkCenter(source, 1., 2., 3.);
    checkAfterCenter(source, 4., 5., 6., 7., 8., 9., 10., 0);
  }
}

BOOST_AUTO_TEST_CASE(malformed_first_field_keeps_everything_after_the_centre)
{
  // As above, failing at x. The centre is not checked: y and z are never set.
  std::istringstream input("abc 2 3 4 5 6 7 8 9 10 11\n");
  evgen::LightSourceParameters source = sentinelSource();

  BOOST_TEST(!evgen::readLightSourceParameters(input, source));
  BOOST_TEST(source.center.X() == 0.);
  checkAfterCenter(source, -4., -5., -6., -7., -8., -9., -10., -11);
}
