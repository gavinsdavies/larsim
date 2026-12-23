////////////////////////////////////////////////////////////////////////
/// \file  NucleonDecayAlg_sampleVertex_test.cc
/// \brief Characterization tests of evgen::nucleondecay::sampleVertex
///
/// Line numbers (L...) refer to NucleonDecay_module.cc at v11_01_02.
/// CLHEP 2.4.7.1: RandFlat::fire(a, b) returns (b - a) * flat() + a, one
/// flat() per call (RandFlat.icc L132-134).
////////////////////////////////////////////////////////////////////////

#define BOOST_TEST_MODULE (NucleonDecayAlg_sampleVertex_test)
#include "boost/test/unit_test.hpp"

#include "larsim/EventGenerator/GENIE/NucleonDecayAlg.h"

#include "CLHEP/Random/JamesRandom.h"
#include "CLHEP/Random/RandFlat.h"
#include "CLHEP/Random/RandomEngine.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace nd = evgen::nucleondecay;

namespace {

  /// Returns the listed values in order and counts the draws.
  /// A draw past the end of the list throws std::out_of_range.
  class ScriptedEngine : public CLHEP::HepRandomEngine {
  public:
    explicit ScriptedEngine(std::vector<double> values) : fValues{std::move(values)} {}

    double flat() override { return fValues.at(fDraws++); }
    void flatArray(int const size, double* vect) override
    {
      for (int i = 0; i < size; ++i)
        vect[i] = flat();
    }
    void setSeed(long, int) override {}
    void setSeeds(long const*, int) override {}
    void saveStatus(char const*) const override {}
    void restoreStatus(char const*) override {}
    void showStatus() const override {}
    std::string name() const override { return "ScriptedEngine"; }

    std::size_t draws() const { return fDraws; }

  private:
    std::vector<double> fValues;
    std::size_t fDraws{0};
  };

}

BOOST_AUTO_TEST_CASE(draws_are_x_then_y_then_z)
{
  ScriptedEngine engine{{0.25, 0.5, 0.75}};
  CLHEP::RandFlat flatDist{engine};
  // {minx, maxx, miny, maxy, minz, maxz}
  nd::VertexBounds const bounds{-8., 8., 0., 4., 16., 48.};

  nd::Vertex const vertex = nd::sampleVertex(bounds, flatDist);

  // L153: first draw is x, (8 - -8) * 0.25 + -8 = -4
  BOOST_TEST(vertex.X0 == -4.);
  // L154: second draw is y, (4 - 0) * 0.5 + 0 = 2
  BOOST_TEST(vertex.Y0 == 2.);
  // L155: third draw is z, (48 - 16) * 0.75 + 16 = 40
  BOOST_TEST(vertex.Z0 == 40.);
  // L153-155: three fire() calls, so three flat() calls
  BOOST_TEST(engine.draws() == 3u);
}

BOOST_AUTO_TEST_CASE(seeded_stream_matches_the_original_statements)
{
  double const minx = -360.0, maxx = 357.5;
  double const miny = -600.0, maxy = 600.0;
  double const minz = -0.875, maxz = 1394.25;

  long const seed = 12345;
  CLHEP::HepJamesRandom originalEngine{seed};
  CLHEP::HepJamesRandom extractedEngine{seed};
  CLHEP::RandFlat originalDist{originalEngine};
  CLHEP::RandFlat extractedDist{extractedEngine};

  // Several events, so that a change in the number of draws moves later vertices
  for (int event = 0; event < 4; ++event) {
    BOOST_TEST_CONTEXT("event " << event)
    {
      // The three statements of L153-155
      double const X0 = originalDist.fire(minx, maxx);
      double const Y0 = originalDist.fire(miny, maxy);
      double const Z0 = originalDist.fire(minz, maxz);

      nd::Vertex const vertex =
        nd::sampleVertex({minx, maxx, miny, maxy, minz, maxz}, extractedDist);

      // Same engine, same seed, same calls: the values are bit for bit equal
      BOOST_TEST(vertex.X0 == X0);
      BOOST_TEST(vertex.Y0 == Y0);
      BOOST_TEST(vertex.Z0 == Z0);
    }
  }

  // Both engines stand at the same place in the stream: no extra draw at the end
  double const nextOriginal = originalEngine.flat();
  double const nextExtracted = extractedEngine.flat();
  BOOST_TEST(nextExtracted == nextOriginal);
}

BOOST_AUTO_TEST_CASE(zero_width_axes_still_take_a_draw_each)
{
  ScriptedEngine engine{{0.25, 0.5, 0.75}};
  CLHEP::RandFlat flatDist{engine};

  nd::Vertex const vertex = nd::sampleVertex({5., 5., -3., -3., 7., 7.}, flatDist);

  // L153-155 have no branch on the width: 0 * r + min = min, and r is still consumed
  BOOST_TEST(vertex.X0 == 5.);
  BOOST_TEST(vertex.Y0 == -3.);
  BOOST_TEST(vertex.Z0 == 7.);
  BOOST_TEST(engine.draws() == 3u);
}

BOOST_AUTO_TEST_CASE(inverted_box_is_drawn_from_without_check_quirk)
{
  ScriptedEngine engine{{0.25, 0.5, 0.75}};
  CLHEP::RandFlat flatDist{engine};
  // L137-142: the box keeps these starting values if the loop at L143 sees no TPC
  nd::VertexBounds const bounds{1e9, -1e9, 1e9, -1e9, 1e9, -1e9};

  nd::Vertex const vertex = nd::sampleVertex(bounds, flatDist);

  // L153-155 pass min > max to fire() unchecked: (-1e9 - 1e9) * r + 1e9, exact in double
  BOOST_TEST(vertex.X0 == 5e8);
  BOOST_TEST(vertex.Y0 == 0.);
  BOOST_TEST(vertex.Z0 == -5e8);
  BOOST_TEST(engine.draws() == 3u);
}
