////////////////////////////////////////////////////////////////////////
/// \file  NucleonDecayAlg.h
/// \brief Framework-free algorithm of the GENIE nucleon decay generator
///
/// Extracted from NucleonDecay_module.cc. The caller owns all setup: it
/// configures and seeds GENIE, and creates and seeds the CLHEP engine.
///
/// For each event, call the functions in this order:
///   simulateDecay, findVertexBounds, sampleVertex, makeMCTruth
////////////////////////////////////////////////////////////////////////

#ifndef LARSIM_EVENTGENERATOR_GENIE_NUCLEONDECAYALG_H
#define LARSIM_EVENTGENERATOR_GENIE_NUCLEONDECAYALG_H

// GENIE includes
#include "Framework/EventGen/EventRecord.h"
#include "Physics/NucleonDecay/NucleonDecayMode.h"

// larsoft includes
#include "nusimdata/SimulationBase/MCTruth.h"

// c++ includes
#include <memory>

namespace CLHEP {
  class RandFlat;
}
namespace genie {
  class EventRecordVisitorI;
}
namespace geo {
  class GeometryCore;
}

namespace evgen::nucleondecay {

  struct Config {
    genie::NucleonDecayMode_t gOptDecayMode; ///< nucleon decay mode
    int dpdg;                                ///< PDG code of the decayed nucleon
  };

  /// Box from which the decay vertex is drawn [cm]
  struct VertexBounds {
    double minx;
    double maxx;
    double miny;
    double maxy;
    double minz;
    double maxz;
  };

  /// Decay vertex in detector coordinates [cm]
  struct Vertex {
    double X0;
    double Y0;
    double Z0;
  };

  /// Runs GENIE for one nucleon decay in argon.
  /// Not re-entrant: GENIE draws from its process-wide generators and from gRandom.
  std::unique_ptr<genie::EventRecord> simulateDecay(
    Config const& cfg,
    // PHLEX-TRANSITIONAL: GENIE random state is process-global; the caller must seed it
    genie::EventRecordVisitorI const& mcgen);

  /// Smallest box that contains every TPC of cryostat 0.
  VertexBounds findVertexBounds(geo::GeometryCore const& geom);

  /// Draws a vertex uniformly in the box: exactly three draws, in the order x, y, z.
  Vertex sampleVertex(VertexBounds const& bounds,
                      // PHLEX-TRANSITIONAL: random engine, created and seeded by the caller
                      CLHEP::RandFlat& flatDist);

  /// Converts every particle of the GENIE record, in record order, placing each at the vertex.
  simb::MCTruth makeMCTruth(genie::EventRecord const& event, Vertex const& vertex);

} // namespace evgen::nucleondecay

#endif // LARSIM_EVENTGENERATOR_GENIE_NUCLEONDECAYALG_H
