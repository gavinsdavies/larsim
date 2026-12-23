////////////////////////////////////////////////////////////////////////
/// \file  NucleonDecayAlg.cxx
/// \brief Framework-free algorithm of the GENIE nucleon decay generator
////////////////////////////////////////////////////////////////////////

#include "larsim/EventGenerator/GENIE/NucleonDecayAlg.h"

// GENIE includes
#include "Framework/EventGen/EventRecordVisitorI.h"
#include "Framework/GHEP/GHepParticle.h"
#include "Framework/Interaction/Interaction.h"

// larsoft includes
#include "larcorealg/Geometry/GeometryCore.h"
#include "larcorealg/Geometry/TPCGeo.h"
#include "larcoreobj/SimpleTypesAndConstants/geo_types.h"
#include "nusimdata/SimulationBase/MCParticle.h"

// ROOT includes
#include "TCollection.h"
#include "TLorentzVector.h"
#include "TVector3.h"

// CLHEP includes
#include "CLHEP/Random/RandFlat.h"

// c++ includes
#include <string>

namespace evgen::nucleondecay {

  std::unique_ptr<genie::EventRecord> simulateDecay(Config const& cfg,
                                                    genie::EventRecordVisitorI const& mcgen)
  {
    std::unique_ptr<genie::EventRecord> event(new genie::EventRecord);
    int target = 1000180400; //Only use argon target
    int decay = (int)cfg.gOptDecayMode;
    genie::Interaction* interaction = genie::Interaction::NDecay(target, decay, cfg.dpdg);
    event->AttachSummary(interaction);

    // Simulate decay
    mcgen.ProcessEventRecord(event.get());

    //  genie::Interaction *inter = event->Summary();
    //  const genie::InitialState &initState = inter->InitState();
    //  std::cout<<"initState = "<<initState.AsString()<<std::endl;
    //  const genie::ProcessInfo &procInfo = inter->ProcInfo();
    //  std::cout<<"procInfo = "<<procInfo.AsString()<<std::endl;
    return event;
  }

  VertexBounds findVertexBounds(geo::GeometryCore const& geom)
  {
    // Find boundary of active volume
    double minx = 1e9;
    double maxx = -1e9;
    double miny = 1e9;
    double maxy = -1e9;
    double minz = 1e9;
    double maxz = -1e9;
    for (auto const& tpc : geom.Iterate<geo::TPCGeo>(geo::CryostatID{0})) {
      if (minx > tpc.MinX()) minx = tpc.MinX();
      if (maxx < tpc.MaxX()) maxx = tpc.MaxX();
      if (miny > tpc.MinY()) miny = tpc.MinY();
      if (maxy < tpc.MaxY()) maxy = tpc.MaxY();
      if (minz > tpc.MinZ()) minz = tpc.MinZ();
      if (maxz < tpc.MaxZ()) maxz = tpc.MaxZ();
    }
    return {minx, maxx, miny, maxy, minz, maxz};
  }

  Vertex sampleVertex(VertexBounds const& bounds, CLHEP::RandFlat& flatDist)
  {
    // Assign vertice position
    double X0 = flatDist.fire(bounds.minx, bounds.maxx);
    double Y0 = flatDist.fire(bounds.miny, bounds.maxy);
    double Z0 = flatDist.fire(bounds.minz, bounds.maxz);
    return {X0, Y0, Z0};
  }

  simb::MCTruth makeMCTruth(genie::EventRecord const& event, Vertex const& vertex)
  {
    simb::MCTruth truth;

    TIter partitr(&event);
    genie::GHepParticle* part = 0;
    // GHepParticles return units of GeV/c for p.  the V_i are all in fermis
    // and are relative to the center of the struck nucleus.
    // add the vertex X/Y/Z to the V_i for status codes 0 and 1
    int trackid = 0;
    std::string primary("primary");

    while ((part = dynamic_cast<genie::GHepParticle*>(partitr.Next()))) {

      simb::MCParticle tpart(
        trackid, part->Pdg(), primary, part->FirstMother(), part->Mass(), part->Status());

      TLorentzVector pos(vertex.X0, vertex.Y0, vertex.Z0, 0);
      TLorentzVector mom(part->Px(), part->Py(), part->Pz(), part->E());
      tpart.AddTrajectoryPoint(pos, mom);
      if (part->PolzIsSet()) {
        TVector3 polz;
        part->GetPolarization(polz);
        tpart.SetPolarization(polz);
      }
      tpart.SetRescatter(part->RescatterCode());
      truth.Add(tpart);

      ++trackid;
    } // end loop to convert GHepParticles to MCParticles
    truth.SetOrigin(simb::kUnknown);
    return truth;
  }

} // namespace evgen::nucleondecay
