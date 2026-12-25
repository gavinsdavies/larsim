////////////////////////////////////////////////////////////////////////
/// \file  CORSIKAGenAlg.h
/// \brief Framework-free part of the CORSIKA generator: shower normalization,
///        sampling of the pregenerated shower databases, selection of particles.
///
/// Extracted from CORSIKAGen_module.cc, whose class documentation describes the
/// method (normalization, surface coverage, timing) and the configuration.
///
/// Units, unless noted: lengths in cm, energies and momenta in GeV.
////////////////////////////////////////////////////////////////////////

#ifndef LARSIM_EVENTGENERATOR_CORSIKA_CORSIKAGENALG_H
#define LARSIM_EVENTGENERATOR_CORSIKA_CORSIKAGENALG_H

#include "nusimdata/SimulationBase/MCParticle.h"
#include "nusimdata/SimulationBase/MCTruth.h"

#include "TString.h"

#include <array>
#include <functional>
#include <string>
#include <utility>
#include <vector>

class TDatabasePDG;
struct sqlite3;
namespace CLHEP {
  class HepRandomEngine;
  class RandFlat;
}

namespace evgen::corsika {

  /// Limits of a box: x(min), x(max), y(min), y(max), z(min), z(max) [cm]
  using BoxLimits = std::array<double, 6>;

  /// Generator configuration. The defaults are in the module's FHiCL lookup.
  struct Config {
    double projectToHeight; ///< Height to which particles will be projected [cm]
    std::vector<double>
      showerFluxConstants; ///< Set of flux constants to be associated with each shower data file
    double sampleTime;     ///< Duration of sample [s]
    double toffset;        ///< Time offset of sample [s]
    std::vector<double>
      buffBox; ///< Buffer box extensions to cryostat in each direction (6 of them: x_lo,x_hi,y_lo,y_hi,z_lo,z_hi) [cm]
    double
      showerAreaExtension; ///< Extend distribution of corsika particles in x,z by this much (e.g. 1000 will extend 10 m in -x, +x, -z, and +z) [cm]
    double
      randomXZShift; ///< Each shower will be shifted by a random amount in xz so that showers won't repeatedly sample the same space [cm]
  };

  /// Quantities computed once, from the geometry and the shower databases.
  struct ShowerSetup {
    BoxLimits
      showerBounds; ///< Boundaries of area over which showers are to be distributed (x(min), x(max), _unused_, y, z(min), z(max) )
    std::vector<double>
      nShowersPerEvent; ///< Number of showers to put in each event of duration sampleTime; one per showerinput
    std::vector<int> maxShowers; ///< Max number of showers to query, one per showerinput
    double
      toffsetCorsika; ///< Timing offset to account for propagation time through atmosphere, populated from db [ns]
  };

  /// Content of table `input` of one shower database.
  struct InputInfo {
    double upperLimitOfEnergyRange; ///< `erange_high`
    double lowerLimitOfEnergyRange; ///< `erange_low`
    double energySlope;             ///< `eslope`
    int maxShowers;                 ///< `nshow`: number of showers in the database
  };

  /**
   * @brief Called by `generateShowers()` at the points where it has something to report.
   *
   * The caller decides what to do with the reports (the art module logs them).
   * An empty function is skipped. The functions must not draw random numbers from
   * the engines that `generateShowers()` uses.
   */
  struct Reports {
    /// Number of showers drawn for an input, before the first query on that input.
    std::function<void(int input, double mean, int nShowers)> showersDrawn;
    /// SQL statement of the next query, before it is prepared.
    std::function<void(TString const& statement)> queryBuilt;
  };

  // --- setup ---------------------------------------------------------------

  /**
   * @brief Chooses one of the files that match a pattern.
   * @param flist matching files (name and size)
   * @param path directory of the pattern (only for the error message)
   * @param pattern file name pattern (only for the error message)
   * @param flat flat distribution in ]0,1[
   * @return index of the chosen file in `flist`
   * @throw cet::exception (category `"CORSIKAGen"`) if `flist` is empty
   *
   * One number is drawn if there is more than one file, none otherwise.
   */
  unsigned int chooseFile(std::vector<std::pair<std::string, long>> const& flist,
                          std::string const& path,
                          std::string const& pattern,
                          CLHEP::RandFlat& flat); // PHLEX-TRANSITIONAL: random engine

  /// Returns the boundaries showers are distributed in, from the cryostat
  /// boundaries, with x and z extended by `showerAreaExtension` on each side.
  BoxLimits computeShowerBounds(std::vector<BoxLimits> const& cryostats,
                                double showerAreaExtension);

  /// Returns the area [m^2] of the x,z rectangle in `showerBounds` [cm].
  double computeShowersArea(BoxLimits const& showerBounds);

  /// Reads the first row of table `input`.
  /// @throw cet::exception (category `"CORSIKAGen"`) if the query fails or has no row
  InputInfo readInputInfo(sqlite3* db);

  /// Returns the average number of showers per event for one shower input.
  /// @param info energy range and spectrum of the input
  /// @param showersArea area the showers are distributed over [m^2]
  /// @param showerFluxConstant flux constant of the input
  /// @param sampleTime duration of the sample [s]
  double computeNShowers(InputInfo const& info,
                         double showersArea,
                         double showerFluxConstant,
                         double sampleTime);

  /// Reads the minimum particle time [ns] of one shower database.
  /// @throw cet::exception (category `"CORSIKAGen"`) if the query fails or has no row
  double readMinParticleTime(sqlite3* db);

  /// Returns the smallest of the minimum particle times, one per input (0 if there is none).
  double computeTOffset(std::vector<double> const& minParticleTimes);

  // --- event ---------------------------------------------------------------

  double wrapvar(const double var, const double low, const double high);
  double wrapvarBoxNo(const double var, const double low, const double high, int& boxno);

  /**
   * @brief Propagates a point back to the surface of a box.
   * @param xyz coordinates of the point to be propagated (`{ x, y, z }`)
   * @param dxyz direction of the point (`{ dx, dy, dz }`)
   * @param xlo lower _x_ coordinate of the target box
   * @param xhi upper _x_ coordinate of the target box
   * @param ylo lower _y_ coordinate of the target box
   * @param yhi upper _y_ coordinate of the target box
   * @param zlo lower _z_ coordinate of the target box
   * @param zhi upper _z_ coordinate of the target box
   * @param xyzout _(output, room for at least 3 numbers)_ propagated point
   *
   * The point `xyz`, assumed to be inside the box, is propagated at the level
   * of _the closest among the sides of the box_. Note that this means the
   * propagated point might still be not on the surface of the box, even if it
   * would later reach it.
   * It is anyway guaranteed that `xyzout` is not inside the target box, and
   * that at least one of its three coordinates is on the box surface.
   */
  void ProjectToBoxEdge(const double xyz[],
                        const double dxyz[],
                        const double xlo,
                        const double xhi,
                        const double ylo,
                        const double yhi,
                        const double zlo,
                        const double zhi,
                        double xyzout[]);

  /**
   * @brief Draws the showers of one event and projects their particles back.
   * @param cfg generator configuration
   * @param setup quantities computed at the start of the job
   * @param dbs open shower databases, one per input (not owned)
   * @param worldBox limits of the world volume
   * @param reports functions to call with the number of showers and the queries
   * @param pdgt particle database, for the masses (ROOT global, not thread-safe)
   * @param genEngine engine for the queries, and the shower times and positions
   * @param poisEngine engine for the number of showers
   * @return all the particles of the event, before any cut on the cryostats
   * @throw cet::exception (category `"CORSIKAGen"`) if a query fails
   *
   * For each input: one Poisson draw from `poisEngine`; then for each query one
   * draw from `genEngine`, and five more each time the shower number changes from
   * one row to the next. The last shower number is remembered between queries and
   * between inputs.
   */
  simb::MCTruth generateShowers(
    Config const& cfg,
    ShowerSetup const& setup,
    std::vector<sqlite3*> const& dbs,
    BoxLimits const& worldBox,
    Reports const& reports,
    TDatabasePDG const& pdgt,           // PHLEX-TRANSITIONAL: ROOT global
    CLHEP::HepRandomEngine& genEngine,  // PHLEX-TRANSITIONAL: random engine
    CLHEP::HepRandomEngine& poisEngine); // PHLEX-TRANSITIONAL: random engine

  /// Returns whether the line through `x0` with direction `dx` crosses the surface of a box.
  bool intersectsBox(const double x0[], const double dx[], BoxLimits const& bounds);

  /**
   * @brief Selects the particles whose straight projection crosses any cryostat.
   * @param pretruth particles to select from
   * @param cryostats limits of the cryostats
   * @param buffBox six shifts added to the limits of each cryostat [cm]
   * @return selected particles, in the same order, with origin `simb::kCosmicRay`
   */
  simb::MCTruth selectCrossingParticles(simb::MCTruth const& pretruth,
                                        std::vector<BoxLimits> const& cryostats,
                                        std::vector<double> const& buffBox);

} // namespace evgen::corsika

#endif // LARSIM_EVENTGENERATOR_CORSIKA_CORSIKAGENALG_H
