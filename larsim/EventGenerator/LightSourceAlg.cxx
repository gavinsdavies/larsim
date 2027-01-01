/**
 * @file   larsim/EventGenerator/LightSourceAlg.cxx
 * @brief  Photon sampling for an extended isotropic light source: implementation.
 * @see    larsim/EventGenerator/LightSourceAlg.h
 */

// library header
#include "larsim/EventGenerator/LightSourceAlg.h"

#include "cetlib/pow.h" // cet::square()
// PHLEX-TRANSITIONAL: logging
#include "messagefacility/MessageLogger/MessageLogger.h"

// ROOT and CLHEP libraries
#include "TGeoManager.h"
#include "TGeoMaterial.h"
#include "TGeoNavigator.h"
#include "TGeoNode.h"
#include "TGeoVolume.h"
#include "TLorentzVector.h"

#include "CLHEP/Random/RandFlat.h"
#include "CLHEP/Random/RandGaussQ.h"
#include "CLHEP/Random/RandomEngine.h"

// C++ includes
#include <cassert>
#include <cmath>
#include <istream>
#include <string>
#include <utility> // std::move()

namespace evgen {

  //----------------------------------------------------------------------------
  LightSourceSample sampleLightSource(LightSourceDistributions const& distributions,
                                      LightSourceParameters const& source,
                                      double const nMaxFactor,
                                      MaterialPointFilter& filter,
                                      CLHEP::HepRandomEngine& engine)
  {
    CLHEP::RandFlat flat(engine, -1.0, 1.0);
    CLHEP::RandGaussQ gauss(engine);

    simb::MCTruth mct;
    mct.SetOrigin(simb::kSingleParticle);

    unsigned long long int const nMax =
      static_cast<unsigned long long int>(double(source.n) * nMaxFactor);
    unsigned long long int fired = 0ULL;
    while (mct.NParticles() < source.n) {
      if (fired >= nMax) break;

      // Choose momentum (supplied in eV, convert to GeV)
      double const p = 1e-9 * ((distributions.pDist == LightSourceDistributions::kGAUS) ?
                                 gauss.fire(source.p, source.sigmaP) :
                                 source.p + source.sigmaP * flat.fire());

      // Choose position
      ++fired;
      geo::Point_t x;
      if (source.pointSource) { x = source.center; }
      else {
        // the braces make the order of the draws x, y, z
        if (distributions.posDist == LightSourceDistributions::kGAUS) {
          x = {gauss.fire(source.center.X(), source.sigmaX),
               gauss.fire(source.center.Y(), source.sigmaY),
               gauss.fire(source.center.Z(), source.sigmaZ)};
        }
        else {
          x = {source.center.X() + source.sigmaX * flat.fire(),
               source.center.Y() + source.sigmaY * flat.fire(),
               source.center.Z() + source.sigmaZ * flat.fire()};
        }

        if (!filter.accept(x)) continue;
      }

      // Choose time
      double t;
      if (distributions.tDist == LightSourceDistributions::kGAUS) {
        t = gauss.fire(source.t, source.sigmaT);
      }
      else {
        t = source.t + source.sigmaT * flat.fire();
      }

      //assume the position is relative to the center of the TPC
      //x += fTPCCenter;

      TLorentzVector const shotPos(x.X(), x.Y(), x.Z(), t);

      // Choose angles
      double costh = flat.fire();
      double sinth = std::sqrt(1.0 - cet::square(costh));
      double phi = 2 * M_PI * flat.fire();

      // Generate momentum 4-vector

      TLorentzVector const shotMom(p * sinth * cos(phi), p * sinth * sin(phi), p * costh, p);

      int trackid = -(mct.NParticles() +
                      1); // set track id to -i as these are all primary particles and have id <= 0
      std::string primary("primary");
      int PDG = 0; //optical photons have PDG 0

      simb::MCParticle part(trackid, PDG, primary);
      part.AddTrajectoryPoint(shotPos, shotMom);

      mct.Add(part);
    }

    return {std::move(mct), fired};
  } // sampleLightSource()

  // ---------------------------------------------------------------------------
  // --- MaterialPointFilter
  // ---------------------------------------------------------------------------
  MaterialPointFilter::MaterialPointFilter(TGeoManager* manager,
                                           std::set<std::string> const& materialNames)
    : fManager(manager), fNavigator(fManager->AddNavigator()), fMaterials(materialNames)
  {
    assert(fManager);
    assert(fNavigator);
  }

  // ---------------------------------------------------------------------------
  MaterialPointFilter::~MaterialPointFilter()
  {
    fManager->RemoveNavigator(fNavigator); // this deletes the navigator
    fNavigator = nullptr;
  } // MaterialPointFilter::~MaterialPointFilter()

  // ---------------------------------------------------------------------------
  TGeoMaterial const* MaterialPointFilter::materialAt(geo::Point_t const& point)
  {
    TGeoNode const* node = fNavigator->FindNode(point.X(), point.Y(), point.Z());
    return node ? node->GetVolume()->GetMaterial() : nullptr;
  } // MaterialPointFilter::materialAt()

  // ---------------------------------------------------------------------------
  bool MaterialPointFilter::accept(geo::Point_t const& point)
  {
    if (fMaterials.empty()) return true;
    TGeoMaterial const* material = materialAt(point);
    // PHLEX-TRANSITIONAL: logging
    MF_LOG_TRACE("LightSource") << "Material at " << point << ": "
                                << (material ? material->GetName() : "not found");
    return material ? (fMaterials.count(material->GetName()) > 0) : false;
  } // MaterialPointFilter::accept()

  //----------------------------------------------------------------------------
  bool readLightSourceParameters(std::istream& input, LightSourceParameters& source)
  {
    double x, y, z;
    input >> x >> y >> z >> source.t >> source.sigmaX >> source.sigmaY >> source.sigmaZ >>
      source.sigmaT >> source.p >> source.sigmaP >> source.n;
    source.center = {x, y, z};
    if (!input.good()) return false;

    std::string dummy;
    std::getline(input, dummy); // this can fail for what I care
    return true;
  } // readLightSourceParameters()

  // ---------------------------------------------------------------------------

} // namespace evgen
