////////////////////////////////////////////////////////////////////////
// File:        PDFastSimPVSAlg.cxx
// Description: see PDFastSimPVSAlg.h
////////////////////////////////////////////////////////////////////////
#include "larsim/PhotonPropagation/PDFastSimPVSAlg.h"

// LArSoft libraries
#include "larsim/PhotonPropagation/ScintTimeTools/ScintTime.h"

#include "messagefacility/MessageLogger/MessageLogger.h" // PHLEX-TRANSITIONAL: logging

#include "CLHEP/Units/SystemOfUnits.h"

#include <cmath>
#include <limits>
#include <utility>

namespace phot {

  //......................................................................
  PDFastSimPVSResult SimulatePhotonsPVS(PDFastSimPVSConfig const& cfg,
                                        std::vector<sim::SimEnergyDeposit> const& edeps,
                                        VisibilityLookup const& getAllVisibilities,
                                        PoissonSampler const& firePoisson,
                                        ScintTime& scintTime,
                                        PropagationTimeSampler const& propagationTime)
  {
    std::vector<int> PDChannelToSOCMapDirect(cfg.nOpChannels, -1);  // Where each OpChan is.
    std::vector<int> PDChannelToSOCMapReflect(cfg.nOpChannels, -1); // Where each OpChan is.

    PDFastSimPVSResult result;
    // SimPhotonsLite
    auto& dir_phlitcol(result.photonsLite);
    auto& ref_phlitcol(result.photonsLiteReflected);
    // SimPhotons
    auto& dir_photcol(result.photons);
    auto& ref_photcol(result.photonsReflected);
    if (cfg.useLitePhotons) {
      dir_phlitcol.resize(cfg.nOpChannels);
      ref_phlitcol.resize(cfg.nOpChannels);
      for (unsigned int i = 0; i < cfg.nOpChannels; i++) {
        dir_phlitcol[i].OpChannel = i;
        ref_phlitcol[i].OpChannel = i;
      }
    }
    else { // SimPhotons
      dir_photcol.resize(cfg.nOpChannels);
      ref_photcol.resize(cfg.nOpChannels);
      for (unsigned int i = 0; i < cfg.nOpChannels; i++) {
        dir_photcol[i].fOpChannel = i;
        ref_photcol[i].fOpChannel = i;
      }
    }

    int num_points = 0;
    for (auto const& edepi : edeps) {
      num_points++;

      int nphot_fast = edepi.NumFPhotons();
      int nphot_slow = edepi.NumSPhotons();
      if (!((nphot_fast > 0 && cfg.doFastComponent) || (nphot_slow > 0 && cfg.doSlowComponent)))
        continue;

      auto const& prt = edepi.MidPoint();

      // Visibilities may be a view of the same memory as Visibilities_Ref (see VisibilityLookup):
      // do both lookups before reading either of them.
      MappedCounts_t Visibilities = getAllVisibilities(prt, false);
      MappedCounts_t Visibilities_Ref;
      if (cfg.storeReflected) {
        Visibilities_Ref = getAllVisibilities(prt, true);
        if (!Visibilities_Ref)
          // PHLEX-TRANSITIONAL: logging
          mf::LogWarning("PDFastSimPVS") << "Fail to get visibilities for reflected photons.";
      }

      if (!Visibilities) {
        //throw cet::exception("PDFastSimPVS")
        // PHLEX-TRANSITIONAL: logging
        mf::LogWarning("PDFastSimPVS")
          << "There is no entry in the PhotonLibrary for this position in space. Position: "
          << edepi.MidPoint() << "\n Move to next point";
        continue;
      }

      int trackID = edepi.TrackID();
      int nphot = edepi.NumPhotons();
      double edeposit = edepi.Energy() / nphot;
      double pos[3] = {edepi.MidPointX(), edepi.MidPointY(), edepi.MidPointZ()};

      geo::Point_t const ScintPoint = {pos[0], pos[1], pos[2]};

      // loop through direct photons then reflected photons cases
      size_t DoReflected = (cfg.storeReflected) ? 1 : 0;
      for (size_t Reflected = 0; Reflected <= DoReflected; ++Reflected) {
        for (unsigned int channel = 0; channel < cfg.nOpChannels; ++channel) {

          double visibleFraction = (Reflected) ? Visibilities_Ref[channel] : Visibilities[channel];
          if (visibleFraction < 1e-9) continue; // voxel is not visible at this optical channel

          // number of detected photons
          int ndetected_fast = (nphot_fast > 0) ? firePoisson(nphot_fast * visibleFraction) : 0;
          int ndetected_slow = (nphot_slow > 0) ? firePoisson(nphot_slow * visibleFraction) : 0;
          if (!((ndetected_fast > 0 && cfg.doFastComponent) ||
                (ndetected_slow > 0 && cfg.doSlowComponent)))
            continue;

          // calculate propagation times if included, does not matter whether fast or slow photon
          std::vector<double> transport_time;
          if (cfg.includePropTime) {
            transport_time.resize(ndetected_fast + ndetected_slow);
            propagationTime(transport_time, ScintPoint, channel, Reflected);
          }

          // SimPhotonsLite case
          if (cfg.useLitePhotons) {
            sim::OpDetBacktrackerRecord tmpbtr(channel);
            if (ndetected_fast > 0 && cfg.doFastComponent) {
              for (int i = 0; i < ndetected_fast; ++i) {
                // calculate the time at which each photon is seen
                double dtime = edepi.StartT() + scintTime.fastScintTime();
                if (cfg.includePropTime) dtime += transport_time[i];
                int time(dtime > static_cast<double>(std::numeric_limits<int>::max()) ?
                           std::numeric_limits<int>::max() :
                           static_cast<int>(std::round(dtime)));
                if (Reflected)
                  ++ref_phlitcol[channel].DetectedPhotons[time];
                else
                  ++dir_phlitcol[channel].DetectedPhotons[time];
                tmpbtr.AddScintillationPhotons(trackID, time, 1, pos, edeposit);
              }
            }
            if ((ndetected_slow > 0) && cfg.doSlowComponent) {
              for (int i = 0; i < ndetected_slow; ++i) {
                // calculate the time at which each photon is seen
                double dtime = edepi.StartT() + scintTime.slowScintTime();
                if (cfg.includePropTime) dtime += transport_time[ndetected_fast + i];
                int time(dtime > static_cast<double>(std::numeric_limits<int>::max()) ?
                           std::numeric_limits<int>::max() :
                           static_cast<int>(std::round(dtime)));
                if (Reflected)
                  ++ref_phlitcol[channel].DetectedPhotons[time];
                else
                  ++dir_phlitcol[channel].DetectedPhotons[time];
                tmpbtr.AddScintillationPhotons(trackID, time, 1, pos, edeposit);
              }
            }
            if (Reflected)
              AddOpDetBTR(result.backtrackerRecordsReflected, PDChannelToSOCMapReflect, tmpbtr);
            else
              AddOpDetBTR(result.backtrackerRecords, PDChannelToSOCMapDirect, tmpbtr);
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
              for (int i = 0; i < ndetected_fast; ++i) {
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
              for (int i = 0; i < ndetected_slow; ++i) {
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

    return result;
  }

  //......................................................................
  void AddOpDetBTR(std::vector<sim::OpDetBacktrackerRecord>& opbtr,
                   std::vector<int>& ChannelMap,
                   const sim::OpDetBacktrackerRecord& btr)
  {
    int iChan = btr.OpDetNum();
    if (ChannelMap[iChan] < 0) {
      ChannelMap[iChan] = opbtr.size();
      opbtr.emplace_back(std::move(btr));
    }
    else {
      size_t idtest = ChannelMap[iChan];
      auto const& timePDclockSDPsMap = btr.timePDclockSDPsMap();
      for (auto const& timePDclockSDP : timePDclockSDPsMap) {
        for (auto const& sdp : timePDclockSDP.second) {
          double xyz[3] = {sdp.x, sdp.y, sdp.z};
          opbtr.at(idtest).AddScintillationPhotons(
            sdp.trackID, timePDclockSDP.first, sdp.numPhotons, xyz, sdp.energy);
        }
      }
    }
  }

} // namespace phot
