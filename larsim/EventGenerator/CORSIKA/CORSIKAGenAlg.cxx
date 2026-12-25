////////////////////////////////////////////////////////////////////////
/// \file  CORSIKAGenAlg.cxx
/// \brief Framework-free part of the CORSIKA generator.
////////////////////////////////////////////////////////////////////////

#include "larsim/EventGenerator/CORSIKA/CORSIKAGenAlg.h"

#include "cetlib_except/exception.h"

#include "TDatabasePDG.h"
#include "TLorentzVector.h"
#include "TParticlePDG.h"

#include "CLHEP/Random/RandFlat.h"
#include "CLHEP/Random/RandPoissonQ.h"
#include "CLHEP/Random/RandomEngine.h"

#include <sqlite3.h>

#include <cmath>
#include <ostream>

namespace evgen::corsika {

  unsigned int chooseFile(std::vector<std::pair<std::string, long>> const& flist,
                          std::string const& path,
                          std::string const& pattern,
                          CLHEP::RandFlat& flat)
  {
    unsigned int selIndex = -1;
    if (flist.size() == 1) { //0th element is the search path:pattern
      selIndex = 0;
    }
    else if (flist.size() > 1) {
      selIndex = (unsigned int)(flat() * (flist.size() - 1) +
                                0.5); //rnd with rounding, dont allow picking the 0th element
    }
    else {
      throw cet::exception("CORSIKAGen")
        << "No files returned for path:pattern: " << path << ":" << pattern << std::endl;
    }
    return selIndex;
  }

  BoxLimits computeShowerBounds(std::vector<BoxLimits> const& cryostats,
                                double const showerAreaExtension)
  {
    //compute shower area based on the maximal x,z dimensions of cryostat boundaries + showerAreaExtension
    BoxLimits showerBounds = {0., 0., 0., 0., 0., 0.};
    for (auto const& bounds : cryostats) {
      for (unsigned int bnd = 0; bnd < 6; bnd++) {
        if (fabs(bounds[bnd]) > fabs(showerBounds[bnd])) { showerBounds[bnd] = bounds[bnd]; }
      }
    }
    //add on showerAreaExtension without being clever
    showerBounds[0] = showerBounds[0] - showerAreaExtension;
    showerBounds[1] = showerBounds[1] + showerAreaExtension;
    showerBounds[4] = showerBounds[4] - showerAreaExtension;
    showerBounds[5] = showerBounds[5] + showerAreaExtension;
    return showerBounds;
  }

  double computeShowersArea(BoxLimits const& showerBounds)
  {
    return (showerBounds[1] / 100 - showerBounds[0] / 100) *
           (showerBounds[5] / 100 - showerBounds[4] / 100);
  }

  InputInfo readInputInfo(sqlite3* db)
  {
    //db variables
    sqlite3_stmt* statement;
    const std::string kStatement("select erange_high,erange_low,eslope,nshow from input");
    InputInfo info{0., 0., 0., 0};

    //build and do query to get run info from databases
    //  double thisrnd=flat();//need a new random number for each query
    if (sqlite3_prepare(db, kStatement.c_str(), -1, &statement, 0) == SQLITE_OK) {
      int res = 0;
      res = sqlite3_step(statement);
      if (res == SQLITE_ROW) {
        info.upperLimitOfEnergyRange = sqlite3_column_double(statement, 0);
        info.lowerLimitOfEnergyRange = sqlite3_column_double(statement, 1);
        info.energySlope = sqlite3_column_double(statement, 2);
        info.maxShowers = sqlite3_column_int(statement, 3);
      }
      else {
        throw cet::exception("CORSIKAGen") << "Unexpected sqlite3_step return value: (" << res
                                           << "); "
                                           << "ERROR:" << sqlite3_errmsg(db) << "\n";
      }
    }
    else {
      throw cet::exception("CORSIKAGen") << "Error preparing statement: (" << kStatement << "); "
                                         << "ERROR:" << sqlite3_errmsg(db) << "\n";
    }
    return info;
  }

  double computeNShowers(InputInfo const& info,
                         double const showersArea,
                         double const showerFluxConstant,
                         double const sampleTime)
  {
    double const oneMinusGamma = 1 + info.energySlope;
    double const EiToOneMinusGamma = pow(info.lowerLimitOfEnergyRange, oneMinusGamma);
    double const EfToOneMinusGamma = pow(info.upperLimitOfEnergyRange, oneMinusGamma);

    //this is computed, how?
    double NShowers = (M_PI * showersArea * showerFluxConstant *
                       (EfToOneMinusGamma - EiToOneMinusGamma) / oneMinusGamma) *
                      sampleTime;
    return NShowers;
  }

  double readMinParticleTime(sqlite3* db)
  {
    sqlite3_stmt* statement;
    const std::string kStatement("select min(t) from particles");
    double t = 0.;

    //build and do query to get run min(t) from each db
    if (sqlite3_prepare(db, kStatement.c_str(), -1, &statement, 0) == SQLITE_OK) {
      int res = 0;
      res = sqlite3_step(statement);
      if (res == SQLITE_ROW) { t = sqlite3_column_double(statement, 0); }
      else {
        throw cet::exception("CORSIKAGen") << "Unexpected sqlite3_step return value: (" << res
                                           << "); "
                                           << "ERROR:" << sqlite3_errmsg(db) << "\n";
      }
    }
    else {
      throw cet::exception("CORSIKAGen") << "Error preparing statement: (" << kStatement << "); "
                                         << "ERROR:" << sqlite3_errmsg(db) << "\n";
    }
    return t;
  }

  double computeTOffset(std::vector<double> const& minParticleTimes)
  {
    double toffsetCorsika = 0.;
    for (std::size_t i = 0; i < minParticleTimes.size(); i++) {
      double const t = minParticleTimes[i];
      if (i == 0 || t < toffsetCorsika) toffsetCorsika = t;
    }
    return toffsetCorsika;
  }

  double wrapvar(const double var, const double low, const double high)
  {
    //wrap variable so that it's always between low and high
    return (var - (high - low) * floor(var / (high - low))) + low;
  }

  double wrapvarBoxNo(const double var, const double low, const double high, int& boxno)
  {
    //wrap variable so that it's always between low and high
    boxno = int(floor(var / (high - low)));
    return (var - (high - low) * floor(var / (high - low))) + low;
  }

  void ProjectToBoxEdge(const double xyz[],
                        const double indxyz[],
                        const double xlo,
                        const double xhi,
                        const double ylo,
                        const double yhi,
                        const double zlo,
                        const double zhi,
                        double xyzout[])
  {

    //we want to project backwards, so take mirror of momentum
    const double dxyz[3] = {-indxyz[0], -indxyz[1], -indxyz[2]};

    // Compute the distances to the x/y/z walls
    double dx = 99.E99;
    double dy = 99.E99;
    double dz = 99.E99;
    if (dxyz[0] > 0.0) { dx = (xhi - xyz[0]) / dxyz[0]; }
    else if (dxyz[0] < 0.0) {
      dx = (xlo - xyz[0]) / dxyz[0];
    }
    if (dxyz[1] > 0.0) { dy = (yhi - xyz[1]) / dxyz[1]; }
    else if (dxyz[1] < 0.0) {
      dy = (ylo - xyz[1]) / dxyz[1];
    }
    if (dxyz[2] > 0.0) { dz = (zhi - xyz[2]) / dxyz[2]; }
    else if (dxyz[2] < 0.0) {
      dz = (zlo - xyz[2]) / dxyz[2];
    }

    // Choose the shortest distance
    double d = 0.0;
    if (dx < dy && dx < dz)
      d = dx;
    else if (dy < dz && dy < dx)
      d = dy;
    else if (dz < dx && dz < dy)
      d = dz;

    // Make the step
    for (int i = 0; i < 3; ++i) {
      xyzout[i] = xyz[i] + dxyz[i] * d;
    }
  }

  simb::MCTruth generateShowers(Config const& cfg,
                                ShowerSetup const& setup,
                                std::vector<sqlite3*> const& dbs,
                                BoxLimits const& worldBox,
                                Reports const& reports,
                                TDatabasePDG const& pdgt,
                                CLHEP::HepRandomEngine& genEngine,
                                CLHEP::HepRandomEngine& poisEngine)
  {
    //for each input, randomly pull setup.nShowersPerEvent[i] showers from the Particles table
    //and randomly place them in time (between -sampleTime/2 and sampleTime/2)
    //wrap their positions based on the size of the area under consideration
    //based on http://nusoft.fnal.gov/larsoft/doxsvn/html/CRYHelper_8cxx_source.html (Sample)

    //query from sqlite db with select * from particles where shower in (select id from showers ORDER BY substr(id*0.51123124141,length(id)+2) limit 100000) ORDER BY substr(shower*0.51123124141,length(shower)+2);
    //where 0.51123124141 is a random seed to allow randomly selecting rows and should be randomly generated for each query
    //the inner order by is to select randomly from the possible shower id's
    //the outer order by is to make sure the shower numbers are ordered randomly (without this, the showers always come out ordered by shower number
    //and 100000 is the number of showers to be selected at random and needs to be less than the number of showers in the showers table

    simb::MCTruth mctruth;

    //db variables
    sqlite3_stmt* statement;
    const TString kStatement(
      "select shower,pdg,px,py,pz,x,z,t,e from particles where shower in (select id from showers "
      "ORDER BY substr(id*%f,length(id)+2) limit %d) ORDER BY substr(shower*%f,length(shower)+2)");

    CLHEP::RandFlat flat(genEngine);
    CLHEP::RandPoissonQ randpois(poisEngine);

    // figure where to project particles to, based on CRYHelper
    double x1 = worldBox[0], x2 = worldBox[1];
    double y1 = worldBox[2], y2 = worldBox[3];
    double z1 = worldBox[4], z2 = worldBox[5];

    // make the world box slightly smaller so that the projection to
    // the edge avoids possible rounding errors later on with Geant4
    double fBoxDelta = 1.e-5;
    x1 += fBoxDelta;
    x2 -= fBoxDelta;
    y1 += fBoxDelta;
    y2 = cfg.projectToHeight;
    z1 += fBoxDelta;
    z2 -= fBoxDelta;

    //populate mctruth
    int ntotalCtr = 0; //count number of particles added to mctruth
    int lastShower =
      0; //keep track of last shower id so that t can be randomized on every new shower
    int nShowerCntr = 0; //keep track of how many showers are left to be added to mctruth
    int nShowerQry = 0;  //number of showers to query from db
    int shower, pdg;
    double px, py, pz, x, z, tParticleTime, etot,
      showerTime = 0., showerTimex = 0., showerTimez = 0., showerXOffset = 0., showerZOffset = 0.,
      t;
    int const showerInputs = dbs.size();
    for (int i = 0; i < showerInputs; i++) {
      nShowerCntr = randpois.fire(setup.nShowersPerEvent[i]);
      if (reports.showersDrawn) reports.showersDrawn(i, setup.nShowersPerEvent[i], nShowerCntr);

      while (nShowerCntr > 0) {
        //how many showers should we query?
        if (nShowerCntr > setup.maxShowers[i]) {
          nShowerQry = setup.maxShowers[i]; //take the group size
        }
        else {
          nShowerQry = nShowerCntr; //take the rest that are needed
        }
        //build and do query to get nshowers
        double thisrnd = flat(); //need a new random number for each query
        TString kthisStatement = TString::Format(kStatement.Data(), thisrnd, nShowerQry, thisrnd);
        if (reports.queryBuilt) reports.queryBuilt(kthisStatement);
        if (sqlite3_prepare(dbs[i], kthisStatement.Data(), -1, &statement, 0) == SQLITE_OK) {
          int res = 0;
          //loop over database rows, pushing particles into mctruth object
          while (1) {
            res = sqlite3_step(statement);
            if (res == SQLITE_ROW) {
              /*
               * Memo columns:
               * [0] shower
               * [1] particle ID (PDG)
               * [2] momentum: x component [GeV/c]
               * [3] momentum: y component [GeV/c]
               * [4] momentum: z component [GeV/c]
               * [5] position: x component [cm]
               * [6] position: z component [cm]
               * [7] time [ns]
               * [8] energy [GeV]
               */
              shower = sqlite3_column_int(statement, 0);
              if (shower != lastShower) {
                //each new shower gets its own random time and position offsets
                showerTime = 1e9 * (flat() * cfg.sampleTime);  //converting from s to ns
                showerTimex = 1e9 * (flat() * cfg.sampleTime); //converting from s to ns
                showerTimez = 1e9 * (flat() * cfg.sampleTime); //converting from s to ns
                //and a random offset in both z and x controlled by the randomXZShift parameter
                showerXOffset = flat() * cfg.randomXZShift - (cfg.randomXZShift / 2);
                showerZOffset = flat() * cfg.randomXZShift - (cfg.randomXZShift / 2);
              }
              pdg = sqlite3_column_int(statement, 1);
              //get mass for this particle
              double m = 0.; // in GeV
              TParticlePDG* pdgp = pdgt.GetParticle(pdg);
              if (pdgp) m = pdgp->Mass();

              //Note: position/momentum in db have north=-x and west=+z, rotate so that +z is north and +x is west
              //get momentum components
              px = sqlite3_column_double(statement, 4); //uboone x=Particlez
              py = sqlite3_column_double(statement, 3);
              pz = -sqlite3_column_double(statement, 2); //uboone z=-Particlex
              etot = sqlite3_column_double(statement, 8);

              //get/calculate position components
              int boxnoX = 0, boxnoZ = 0;
              x = wrapvarBoxNo(sqlite3_column_double(statement, 6) + showerXOffset,
                               setup.showerBounds[0],
                               setup.showerBounds[1],
                               boxnoX);
              z = wrapvarBoxNo(-sqlite3_column_double(statement, 5) + showerZOffset,
                               setup.showerBounds[4],
                               setup.showerBounds[5],
                               boxnoZ);
              tParticleTime = sqlite3_column_double(
                statement, 7); //time offset, includes propagation time from top of atmosphere
              //actual particle time is particle surface arrival time
              //+ shower start time
              //+ global offset (fcl parameter, in s)
              //- propagation time through atmosphere
              //+ boxNo{X,Z} time offset to make grid boxes have different shower times
              t = tParticleTime + showerTime + (1e9 * cfg.toffset) - setup.toffsetCorsika +
                  showerTimex * boxnoX + showerTimez * boxnoZ;
              //wrap surface arrival so that it's in the desired time window
              t = wrapvar(t, (1e9 * cfg.toffset), 1e9 * (cfg.toffset + cfg.sampleTime));

              simb::MCParticle p(ntotalCtr, pdg, "primary", -200, m, 1);

              //project back to wordvol/projectToHeight
              /*
               * This back propagation goes from a point on the upper surface of
               * the cryostat back to the edge of the world, except that that
               * world is cut short by `projectToHeight` (`y2`) ceiling.
               * The projection will most often lie on that ceiling, but it may
               * end up instead on one of the side edges of the world, or even
               * outside it.
               */
              double xyzo[3];
              double x0[3] = {x, setup.showerBounds[3], z};
              double dx[3] = {px, py, pz};
              ProjectToBoxEdge(x0, dx, x1, x2, y1, y2, z1, z2, xyzo);

              TLorentzVector pos(
                xyzo[0], xyzo[1], xyzo[2], t); // time needs to be in ns to match GENIE, etc
              TLorentzVector mom(px, py, pz, etot);
              p.AddTrajectoryPoint(pos, mom);
              mctruth.Add(p);
              ntotalCtr++;
              lastShower = shower;
            }
            else if (res == SQLITE_DONE) {
              break;
            }
            else {
              throw cet::exception("CORSIKAGen")
                << "Unexpected sqlite3_step return value: (" << res << "); "
                << "ERROR:" << sqlite3_errmsg(dbs[i]) << "\n";
            }
          }
        }
        else {
          throw cet::exception("CORSIKAGen")
            << "Error preparing statement: (" << kthisStatement << "); "
            << "ERROR:" << sqlite3_errmsg(dbs[i]) << "\n";
        }
        nShowerCntr = nShowerCntr - nShowerQry;
      }
    }
    return mctruth;
  }

  bool intersectsBox(const double x0[], const double dx[], BoxLimits const& bounds)
  {
    //calculate the intersection point with each cryostat surface
    bool intersects_cryo = false;
    for (int bnd = 0; bnd != 6; ++bnd) {
      if (bnd < 2) {
        double p2[3] = {bounds[bnd],
                        x0[1] + (dx[1] / dx[0]) * (bounds[bnd] - x0[0]),
                        x0[2] + (dx[2] / dx[0]) * (bounds[bnd] - x0[0])};
        if (p2[1] >= bounds[2] && p2[1] <= bounds[3] && p2[2] >= bounds[4] && p2[2] <= bounds[5]) {
          intersects_cryo = true;
          break;
        }
      }
      else if (bnd >= 2 && bnd < 4) {
        double p2[3] = {x0[0] + (dx[0] / dx[1]) * (bounds[bnd] - x0[1]),
                        bounds[bnd],
                        x0[2] + (dx[2] / dx[1]) * (bounds[bnd] - x0[1])};
        if (p2[0] >= bounds[0] && p2[0] <= bounds[1] && p2[2] >= bounds[4] && p2[2] <= bounds[5]) {
          intersects_cryo = true;
          break;
        }
      }
      else if (bnd >= 4) {
        double p2[3] = {x0[0] + (dx[0] / dx[2]) * (bounds[bnd] - x0[2]),
                        x0[1] + (dx[1] / dx[2]) * (bounds[bnd] - x0[2]),
                        bounds[bnd]};
        if (p2[0] >= bounds[0] && p2[0] <= bounds[1] && p2[1] >= bounds[2] && p2[1] <= bounds[3]) {
          intersects_cryo = true;
          break;
        }
      }
    }
    return intersects_cryo;
  }

  simb::MCTruth selectCrossingParticles(simb::MCTruth const& pretruth,
                                        std::vector<BoxLimits> const& cryostats,
                                        std::vector<double> const& buffBox)
  {
    simb::MCTruth truth;
    truth.SetOrigin(simb::kCosmicRay);

    // loop over particles in the truth object
    for (int i = 0; i < pretruth.NParticles(); ++i) {
      simb::MCParticle particle = pretruth.GetParticle(i);
      const TLorentzVector& v4 = particle.Position();
      const TLorentzVector& p4 = particle.Momentum();
      double x0[3] = {v4.X(), v4.Y(), v4.Z()};
      double dx[3] = {p4.Px(), p4.Py(), p4.Pz()};

      // now check if the particle goes through any cryostat in the detector
      // if so, add it to the truth object.
      for (auto const& cryostat : cryostats) {
        BoxLimits bounds = cryostat;

        //add a buffer box around the cryostat bounds to increase the acceptance and account for scattering
        //By default, the buffer box has zero size
        for (unsigned int cb = 0; cb < 6; cb++)
          bounds[cb] = bounds[cb] + buffBox[cb];

        if (intersectsBox(x0, dx, bounds)) {
          truth.Add(particle);
          break; //leave loop over cryostats to avoid adding particle multiple times
        }        // end if particle goes into a cryostat
      }          // end loop over cryostats in the detector

    } // loop on particles

    return truth;
  }

} // namespace evgen::corsika
