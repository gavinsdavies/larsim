////////////////////////////////////////////////////////////////////////
// File:        PDFastSimPARAlg.cxx
// Description:
// Algorithm of the PDFastSimPAR module; see PDFastSimPARAlg.h.
////////////////////////////////////////////////////////////////////////

#include "larsim/PhotonPropagation/PDFastSimPARAlg.h"

// LArSoft libraries
#include "larsim/PhotonPropagation/OpticalPathTools/OpticalPath.h"
#include "larsim/PhotonPropagation/ScintTimeTools/ScintTime.h"

// PHLEX-TRANSITIONAL: logging (progress message inside the loop on the deposits)
#include "messagefacility/MessageLogger/MessageLogger.h"

// Random numbers
#include "CLHEP/Random/RandPoissonQ.h"
#include "CLHEP/Units/SystemOfUnits.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <vector>

namespace {
  //......................................................................
  void SimpleAddOpDetBTR(std::map<int, sim::OBTRHelper>& opbtr,
                         std::vector<int>& ChannelMap,
                         size_t channel,
                         int trackID,
                         int time,
                         double pos[3],
                         double edeposit,
                         int num_photons)
  {
    if (ChannelMap[channel] < 0) {
      ChannelMap[channel] = opbtr.size();
      opbtr.emplace(channel, channel);
    }
    opbtr.at(channel).AddScintillationPhotonsToMap(trackID, time, num_photons, pos, edeposit);
  }
}

namespace phot {

  //......................................................................
  // calculates number of photons detected given visibility and emitted number of photons
  void detectedNumPhotons(std::vector<int>& DetectedNumPhotons,
                          const std::vector<double>& OpDetVisibilities,
                          const int NumPhotons,
                          CLHEP::RandPoissonQ& randPoissPhot)
  {
    for (size_t i = 0; i < OpDetVisibilities.size(); ++i) {
      DetectedNumPhotons[i] = randPoissPhot.fire(OpDetVisibilities[i] * NumPhotons);
    }
  }

  //......................................................................
  PDFastSimPARResult simulatePhotonsPAR(PDFastSimPARConfig const& cfg,
                                        std::vector<sim::SimEnergyDeposit> const& edeps,
                                        std::vector<geo::Point_t> const& opDetCenters,
                                        PDFastSimPARModels const& models,
                                        OpticalPath& opticalPath,
                                        PropagationTimeFunction const& propagationTime,
                                        ScintTime& scintTime,
                                        CLHEP::RandPoissonQ& randPoissPhot)
  {
    const size_t nOpChannels = opDetCenters.size();

    std::vector<int> PDChannelToSOCMapDirect(nOpChannels, -1);  // Where each OpChan is.
    std::vector<int> PDChannelToSOCMapReflect(nOpChannels, -1); // Where each OpChan is.

    PDFastSimPARResult result;

    //Helpers holding maps
    std::map<int, sim::OBTRHelper> opbtr_helper, opbtr_helper_ref;

    // SimPhotonsLite
    auto& dir_phlitcol = result.photonsLite;
    auto& ref_phlitcol = result.photonsLiteReflected;
    // SimPhotons
    auto& dir_photcol = result.photons;
    auto& ref_photcol = result.photonsReflected;
    if (cfg.useLitePhotons) {
      dir_phlitcol.resize(nOpChannels);
      ref_phlitcol.resize(nOpChannels);
      for (unsigned int i = 0; i < nOpChannels; i++) {
        dir_phlitcol[i].OpChannel = i;
        ref_phlitcol[i].OpChannel = i;
      }
    }
    else { // SimPhotons
      dir_photcol.resize(nOpChannels);
      ref_photcol.resize(nOpChannels);
      for (unsigned int i = 0; i < nOpChannels; i++) {
        dir_photcol[i].fOpChannel = i;
        ref_photcol[i].fOpChannel = i;
      }
    }

    int num_points = 0;
    int num_fastph = 0;
    int num_slowph = 0;
    int num_fastdp = 0;
    int num_slowdp = 0;

    std::map<int, size_t>& skipped_edeps = result.skippedDeposits;

    for (auto const& edepi : edeps) {

      if (!(num_points % 1000)) {
        // PHLEX-TRANSITIONAL: logging (order relative to messages of the models and data products)
        mf::LogTrace("PDFastSimPAR")
          << "SimEnergyDeposit: " << num_points << " " << edepi.TrackID() << " " << edepi.Energy()
          << "\nStart: " << edepi.Start() << "\nEnd: " << edepi.End()
          << "\nNF: " << edepi.NumFPhotons() << "\nNS: " << edepi.NumSPhotons()
          << "\nSYR: " << edepi.ScintYieldRatio() << "\n";
      }
      num_points++;

      int nphot_fast = edepi.NumFPhotons();
      int nphot_slow = edepi.NumSPhotons();

      num_fastph += nphot_fast;
      num_slowph += nphot_slow;

      if (!((nphot_fast > 0 && cfg.doFastComponent) || (nphot_slow > 0 && cfg.doSlowComponent)))
        continue;

      int trackID = edepi.TrackID();
      int nphot = edepi.NumPhotons();
      double edeposit = edepi.Energy() / nphot;
      double pos[3] = {edepi.MidPointX(), edepi.MidPointY(), edepi.MidPointZ()};
      geo::Point_t const ScintPoint = {pos[0], pos[1], pos[2]};

      //Check if we're within the active volume and sim or skip accordingly
      if (cfg.onlyActiveVolume && !models.isInActiveVolume(ScintPoint)) continue;

      //If we're in the active volume (and we want to simulate within it),
      //check which TPC we're in and whether we want to simulate within that TPC
      int scint_point_TPC = models.tpcNumber(ScintPoint);
      auto in_valid_TPC =
        ((cfg.restrictedTPCs.size() == 0) || //If no TPCs specified, simulate in all
         std::find(cfg.restrictedTPCs.begin(), cfg.restrictedTPCs.end(), scint_point_TPC) !=
           cfg.restrictedTPCs.end());
      if (cfg.onlyActiveVolume && !(in_valid_TPC)) {
        skipped_edeps[scint_point_TPC]++;

        continue;
      }

      // direct light
      std::vector<int> DetectedNumFast(nOpChannels);
      std::vector<int> DetectedNumSlow(nOpChannels);

      std::vector<double> OpDetVisibilities;
      models.directVisibilities(OpDetVisibilities, ScintPoint);
      detectedNumPhotons(DetectedNumFast, OpDetVisibilities, nphot_fast, randPoissPhot);
      detectedNumPhotons(DetectedNumSlow, OpDetVisibilities, nphot_slow, randPoissPhot);

      if (cfg.includeAnodeReflections) {
        std::vector<int> AnodeDetectedNumFast(nOpChannels);
        std::vector<int> AnodeDetectedNumSlow(nOpChannels);

        std::vector<double> OpDetVisibilitiesAnode;
        models.reflectedVisibilities(OpDetVisibilitiesAnode, ScintPoint, true);
        detectedNumPhotons(AnodeDetectedNumFast, OpDetVisibilitiesAnode, nphot_fast, randPoissPhot);
        detectedNumPhotons(AnodeDetectedNumSlow, OpDetVisibilitiesAnode, nphot_slow, randPoissPhot);

        // add to existing count
        for (size_t i = 0; i < AnodeDetectedNumFast.size(); ++i) {
          DetectedNumFast[i] += AnodeDetectedNumFast[i];
        }
        for (size_t i = 0; i < AnodeDetectedNumSlow.size(); ++i) {
          DetectedNumSlow[i] += AnodeDetectedNumSlow[i];
        }
      }

      // reflected light, if enabled
      std::vector<int> ReflDetectedNumFast(nOpChannels);
      std::vector<int> ReflDetectedNumSlow(nOpChannels);
      if (cfg.doReflectedLight) {
        std::vector<double> OpDetVisibilitiesRefl;
        models.reflectedVisibilities(OpDetVisibilitiesRefl, ScintPoint, false);
        detectedNumPhotons(ReflDetectedNumFast, OpDetVisibilitiesRefl, nphot_fast, randPoissPhot);
        detectedNumPhotons(ReflDetectedNumSlow, OpDetVisibilitiesRefl, nphot_slow, randPoissPhot);
      }

      // loop through direct photons then reflected photons cases
      size_t DoReflected = (cfg.doReflectedLight) ? 1 : 0;
      for (size_t Reflected = 0; Reflected <= DoReflected; ++Reflected) {
        for (size_t channel = 0; channel < nOpChannels; channel++) {

          if (cfg.opaqueCathode && !opticalPath.isOpDetVisible(ScintPoint, opDetCenters[channel]))
            continue;

          int ndetected_fast = DetectedNumFast[channel];
          int ndetected_slow = DetectedNumSlow[channel];
          if (Reflected) {
            ndetected_fast = ReflDetectedNumFast[channel];
            ndetected_slow = ReflDetectedNumSlow[channel];
          }
          if (!((ndetected_fast > 0 && cfg.doFastComponent) ||
                (ndetected_slow > 0 && cfg.doSlowComponent)))
            continue;

          // calculate propagation time, does not matter whether fast or slow photon
          std::vector<double> transport_time;
          if (cfg.includePropTime) {
            transport_time.resize(ndetected_fast + ndetected_slow);
            propagationTime(transport_time, ScintPoint, channel, Reflected);
          }

          // SimPhotonsLite case
          if (cfg.useLitePhotons) {
            if (ndetected_fast > 0 && cfg.doFastComponent) {
              int n = ndetected_fast;
              num_fastdp += n;
              for (int i = 0; i < n; ++i) {
                // calculates the time at which the photon was produced
                double dtime = edepi.StartT() + scintTime.fastScintTime();
                if (cfg.includePropTime) dtime += transport_time[i];

                int time = static_cast<int>(std::round(dtime));
                if (Reflected) {
                  ++ref_phlitcol[channel].DetectedPhotons[time];
                  SimpleAddOpDetBTR(opbtr_helper_ref,
                                    PDChannelToSOCMapReflect,
                                    channel,
                                    trackID,
                                    time,
                                    pos,
                                    edeposit,
                                    1);
                }
                else {
                  ++dir_phlitcol[channel].DetectedPhotons[time];
                  SimpleAddOpDetBTR(opbtr_helper,
                                    PDChannelToSOCMapDirect,
                                    channel,
                                    trackID,
                                    time,
                                    pos,
                                    edeposit,
                                    1);
                }
              }
            }
            if (ndetected_slow > 0 && cfg.doSlowComponent) {
              int n = ndetected_slow;
              num_slowdp += n;
              for (int i = 0; i < n; ++i) {
                // calculates the time at which the photon was produced
                double dtime = edepi.StartT() + scintTime.slowScintTime();
                if (cfg.includePropTime) dtime += transport_time[ndetected_fast + i];
                int time = static_cast<int>(std::round(dtime));
                if (Reflected) {
                  ++ref_phlitcol[channel].DetectedPhotons[time];
                  SimpleAddOpDetBTR(opbtr_helper_ref,
                                    PDChannelToSOCMapReflect,
                                    channel,
                                    trackID,
                                    time,
                                    pos,
                                    edeposit,
                                    1);
                }
                else {
                  ++dir_phlitcol[channel].DetectedPhotons[time];
                  SimpleAddOpDetBTR(opbtr_helper,
                                    PDChannelToSOCMapDirect,
                                    channel,
                                    trackID,
                                    time,
                                    pos,
                                    edeposit,
                                    1);
                }
              }
            }
          }
          // SimPhotons case
          else {
            sim::OnePhoton photon;
            photon.SetInSD = false;
            photon.InitialPosition = edepi.End();
            photon.MotherTrackID = edepi.TrackID();
            if (Reflected)
              photon.Energy = 2.9 * CLHEP::eV; // 430 nm
            else
              photon.Energy = 9.7 * CLHEP::eV; // 128 nm
            // TODO: un-hardcode and add another energy for Xe scintillation
            if (ndetected_fast > 0 && cfg.doFastComponent) {
              int n = ndetected_fast;
              num_fastdp += n;
              for (int i = 0; i < n; ++i) {
                // calculates the time at which the photon was produced
                double dtime = edepi.StartT() + scintTime.fastScintTime();
                if (cfg.includePropTime) dtime += transport_time[i];
                photon.Time = dtime;
                if (Reflected)
                  ref_photcol[channel].insert(ref_photcol[channel].end(), 1, photon);
                else
                  dir_photcol[channel].insert(dir_photcol[channel].end(), 1, photon);
              }
            }
            if (ndetected_slow > 0 && cfg.doSlowComponent) {
              int n = ndetected_slow;
              num_slowdp += n;
              for (int i = 0; i < n; ++i) {
                double dtime = edepi.StartT() + scintTime.slowScintTime();
                if (cfg.includePropTime) dtime += transport_time[ndetected_fast + i];
                photon.Time = dtime;
                if (Reflected)
                  ref_photcol[channel].insert(ref_photcol[channel].end(), 1, photon);
                else
                  dir_photcol[channel].insert(dir_photcol[channel].end(), 1, photon);
              }
            }
          }
        }
      }
    }

    if (cfg.useLitePhotons) {

      // the constructor of the records moves the content out of the helpers
      for (auto& iopbtr : opbtr_helper) {
        result.backtrackerRecords.emplace_back(iopbtr.second);
      }

      if (cfg.doReflectedLight) {
        for (auto& iopbtr : opbtr_helper_ref) {
          result.backtrackerRecordsReflected.emplace_back(iopbtr.second);
        }
      }
    }

    result.numPoints = num_points;
    result.numFastPhotons = num_fastph;
    result.numSlowPhotons = num_slowph;
    result.numDetectedFastPhotons = num_fastdp;
    result.numDetectedSlowPhotons = num_slowdp;

    return result;
  }

} // namespace phot
