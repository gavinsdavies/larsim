/**
 * @file   larsim/EventGenerator/LightSourceAlg.h
 * @brief  Photon sampling for an extended isotropic light source.
 * @see    larsim/EventGenerator/LightSourceAlg.cxx,
 *         larsim/EventGenerator/LightSource_module.cc
 *
 * Extracted from `evgen::LightSource` (author: Ben Jones, MIT 2010).
 */

#ifndef LARSIM_EVENTGENERATOR_LIGHTSOURCEALG_H
#define LARSIM_EVENTGENERATOR_LIGHTSOURCEALG_H

// nusimdata includes
#include "nusimdata/SimulationBase/MCParticle.h"
#include "nusimdata/SimulationBase/MCTruth.h"

// lar includes
#include "larcoreobj/SimpleTypesAndConstants/geo_vectors.h"

// C++ includes
#include <iosfwd>
#include <set>
#include <string>

class TGeoManager;
class TGeoMaterial;
class TGeoNavigator;

namespace CLHEP {
  class HepRandomEngine;
}

namespace evgen {

  /// Which distribution each photon property is drawn from.
  struct LightSourceDistributions {
    static constexpr int kUNIF = 0;
    static constexpr int kGAUS = 1;

    // Random distributions to use : 1= gauss, 0= uniform
    int posDist;
    int tDist;
    int pDist;
  };

  /// Position, extent, time, momentum and intensity of one light source.
  ///
  /// There are deliberately no default member values: see the note on `fSource`
  /// in `LightSource_module.cc`.
  struct LightSourceParameters {
    geo::Point_t center; ///< Central position of source [cm]
    bool pointSource;    // Point-like light source in center
    double t;            // central t position of source
    double sigmaX;       // x width
    double sigmaY;       // y width
    double sigmaZ;       // z width
    double sigmaT;       // t width
    double p;            // central momentm of photon
    double sigmaP;       // mom width;
    int n;               // number of photons per event
  };

  /// The photons from one light source.
  struct LightSourceSample {
    simb::MCTruth truth;          ///< One primary particle per accepted photon.
    unsigned long long int tries; ///< Number of positions attempted.
  };

  /// Filters a point according to the material at that point.
  class MaterialPointFilter {
  public:
    /// Constructor: sets up the filter configuration.
    /// `materialNames` must outlive this object.
    MaterialPointFilter(TGeoManager* manager, std::set<std::string> const& materialNames);

    ~MaterialPointFilter();

    // This object owns a navigator registered in the geometry manager.
    MaterialPointFilter(MaterialPointFilter const&) = delete;
    MaterialPointFilter& operator=(MaterialPointFilter const&) = delete;

    // @{
    /// Returns whether the specified `point` can be accepted.
    bool accept(geo::Point_t const& point);
    bool operator()(geo::Point_t const& point) { return accept(point); }
    // @}

  private:
    TGeoManager* fManager = nullptr;     ///< ROOT geometry manager.
    TGeoNavigator* fNavigator = nullptr; ///< Our own ROOT geometry navigator.

    /// Names of materials to select.
    std::set<std::string> const& fMaterials;

    /// Returns a pointer to the material of the volume at specified `point`.
    TGeoMaterial const* materialAt(geo::Point_t const& point);

  }; // MaterialPointFilter

  /**
   * @brief Reads all the parameters of a light source from one line of `input`.
   * @param input stream positioned at the start of a line
   * @param[in,out] source the parameters to be overwritten
   * @return whether all reading were successful (`istream::good()`)
   *
   * The line holds `x y z t dx dy dz dt p dp n`. `source.pointSource` is not in
   * the line and is not changed. If reading fails partway, the values up to that
   * point have been overwritten and the later ones are left as they were, except
   * `source.center`, which is always overwritten and is then not to be used.
   */
  bool readLightSourceParameters(std::istream& input, LightSourceParameters& source);

  /**
   * @brief Shoots photons isotropically from a light source.
   * @param distributions which distributions to draw from
   * @param source the light source
   * @param nMaxFactor maximum number of attempted samplings (factor on top of `source.n`)
   * @param filter positions it does not accept are discarded (not used for a point source)
   * @param engine random engine
   * @return the photons, in the order they were shot, and the number of tries
   *
   * The number and order of the random draws are part of the behaviour. Each try
   * draws the momentum, then x, y and z (none for a point source); each accepted
   * try then draws the time, cos(theta) and phi.
   */
  LightSourceSample sampleLightSource(
    LightSourceDistributions const& distributions,
    LightSourceParameters const& source,
    double nMaxFactor,
    MaterialPointFilter& filter,
    CLHEP::HepRandomEngine& engine); // PHLEX-TRANSITIONAL: random engine, seeded by the caller

} // namespace evgen

#endif // LARSIM_EVENTGENERATOR_LIGHTSOURCEALG_H
