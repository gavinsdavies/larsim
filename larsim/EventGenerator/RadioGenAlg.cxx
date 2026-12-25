////////////////////////////////////////////////////////////////////////
/// \file  RadioGenAlg.cxx
/// \brief Generation of radiological decays, independent of the framework
///
/// See `RadioGen_module.cc` for the description of the generator, its
/// configuration and its authors.
////////////////////////////////////////////////////////////////////////

#include "larsim/EventGenerator/RadioGenAlg.h"

// C++ includes.
#include <algorithm> // std::min(), std::max()
#include <cmath>
#include <memory>
#include <regex>
#include <string>
#include <sys/stat.h>
#include <tuple>
#include <utility> // std::pair<>
#include <vector>

// cetlib includes
#include "cetlib/search_path.h"
#include "cetlib_except/exception.h"

// nusimdata includes
#include "nusimdata/SimulationBase/MCParticle.h"
#include "nusimdata/SimulationBase/MCTruth.h"

// lar includes
#include "larcorealg/Geometry/GeoNodePath.h"
#include "larcorealg/Geometry/ROOTGeometryNavigator.h"
#include "larcorealg/Geometry/TransformationMatrix.h"
#include "larcorealg/Geometry/geo_vectors_utils.h" // geo::...::makeFromCoords()
#include "larcoreobj/SimpleTypesAndConstants/geo_vectors.h"
#include "lardataalg/DetectorInfo/DetectorClocksData.h"
#include "lardataalg/DetectorInfo/DetectorPropertiesData.h"
#include "lardataalg/DetectorInfo/DetectorTimings.h"

// root includes

#include "TFile.h"
#include "TGeoBBox.h"
#include "TGeoManager.h"
#include "TGeoMaterial.h"
#include "TGeoMedium.h"
#include "TGeoNode.h"
#include "TGeoVolume.h"
#include "TGraph.h"
#include "TH1.h"
#include "TH1D.h"
#include "TLorentzVector.h"
#include "TMath.h"

#include "CLHEP/Random/RandFlat.h"
#include "CLHEP/Random/RandPoisson.h"

namespace {
  constexpr double m_e = 0.000510998928;     // mass of electron in GeV
  constexpr double m_alpha = 3.727379240;    // mass of an alpha particle in GeV
  constexpr double m_neutron = 0.9395654133; // mass of a neutron in GeV

  typedef int
    ti_PDGID; // These typedefs may look odd, and unecessary. I chose to use them to make the tuples I use later more readable. ti, type integer :JStock
  typedef double
    td_Mass; // These typedefs may look odd, and unecessary. I chose to use them to make the tuples I use later more readable. td, type double  :JStock

  TLorentzVector dirCalc(double p, double m, CLHEP::HepRandomEngine& engine);

  void readfile(evgen::RadioGenSpectra& spectra,
                std::vector<std::string> const& nuclides,
                std::string nuclide,
                std::string const& filename,
                std::string const& PathToFile);

  // itype = pdg code:  1000020040: alpha.  itype=11: beta. -11: positron,  itype=22: gamma.  -1: error
  // t is the kinetic energy in GeV  (= E-m)
  // m = mass in GeV
  // p = momentum in GeV
  void samplespectrum(evgen::RadioGenSpectra const& spectra,
                      std::string nuclide,
                      int& itype,
                      double& t,
                      double& m,
                      double& p,
                      CLHEP::HepRandomEngine& engine);

  // recoded so as to use the LArSoft-managed random number generator
  double samplefromth1d(TH1D const& hist, CLHEP::HepRandomEngine& engine);

  void Ar42Gamma2(std::vector<std::tuple<ti_PDGID, td_Mass, TLorentzVector>>& v_prods,
                  CLHEP::HepRandomEngine& engine);
  void Ar42Gamma3(std::vector<std::tuple<ti_PDGID, td_Mass, TLorentzVector>>& v_prods,
                  CLHEP::HepRandomEngine& engine);
  void Ar42Gamma4(std::vector<std::tuple<ti_PDGID, td_Mass, TLorentzVector>>& v_prods,
                  CLHEP::HepRandomEngine& engine);
  void Ar42Gamma5(std::vector<std::tuple<ti_PDGID, td_Mass, TLorentzVector>>& v_prods,
                  CLHEP::HepRandomEngine& engine);
}

namespace evgen {

  //____________________________________________________________________________
  RadioGenSpectra readSpectra(std::vector<std::string> const& nuclides,
                              std::string const& pathToFile)
  {
    RadioGenSpectra spectra;

    for (std::string const& nuclideName : nuclides) {
      if (nuclideName == "39Ar") {
        readfile(spectra, nuclides, "39Ar", "Argon_39.root", pathToFile);
      }
      else if (nuclideName == "60Co") {
        readfile(spectra, nuclides, "60Co", "Cobalt_60.root", pathToFile);
      }
      else if (nuclideName == "85Kr") {
        readfile(spectra, nuclides, "85Kr", "Krypton_85.root", pathToFile);
      }
      else if (nuclideName == "40K") {
        readfile(spectra, nuclides, "40K", "Potassium_40.root", pathToFile);
      }
      else if (nuclideName == "232Th") {
        readfile(spectra, nuclides, "232Th", "Thorium_232.root", pathToFile);
      }
      else if (nuclideName == "238U") {
        readfile(spectra, nuclides, "238U", "Uranium_238.root", pathToFile);
      }
      else if (nuclideName == "222Rn") {
        continue;
      } //Rn222 is handled separately later
      else if (nuclideName == "59Ni") {
        continue;
      } //Rn222 is handled separately later
      else if (nuclideName == "42Ar") {
        readfile(
          spectra,
          nuclides,
          "42Ar_1",
          "Argon_42_1.root",
          pathToFile); //Each possible beta decay mode of Ar42 is given it's own .root file for now.
        readfile(
          spectra,
          nuclides,
          "42Ar_2",
          "Argon_42_2.root",
          pathToFile); //This allows us to know which decay chain to follow for the dexcitation gammas.
        readfile(
          spectra,
          nuclides,
          "42Ar_3",
          "Argon_42_3.root",
          pathToFile); //The dexcitation gammas are not included in the root files as we want to
        readfile(
          spectra,
          nuclides,
          "42Ar_4",
          "Argon_42_4.root",
          pathToFile); //probabilistically simulate the correct coincident gammas, which we cannot guarantee
        readfile(spectra,
                 nuclides,
                 "42Ar_5",
                 "Argon_42_5.root",
                 pathToFile); //by sampling a histogram.
        continue;
      } //Ar42  is handeled separately later
      else {
        std::string searchName = nuclideName;
        searchName += ".root";
        readfile(spectra, nuclides, nuclideName, searchName, pathToFile);
      }
    }

    return spectra;
  }

  //____________________________________________________________________________
  simb::MCTruth generateDecays(RadioGenCfg const& cfg,
                               RadioGenSpectra const& spectra,
                               TGeoManager& geomanager,
                               CLHEP::HepRandomEngine& engine)
  {
    simb::MCTruth truth;
    truth.SetOrigin(simb::kSingleParticle);

    int trackidcounter = -1; // Serial number for the MC track ID
    for (unsigned int i = 0; i < cfg.nuclide.size(); ++i) {
      sampleOne(cfg, spectra, i, trackidcounter, truth, geomanager, engine);
    } //end loop over nuclides

    return truth;
  }

  //____________________________________________________________________________
  std::size_t addVolume(std::string const& volumeName,
                        TGeoManager const& geomanager,
                        RadioGenCfg& cfg)
  {

    std::vector<geo::GeoNodePath> volumePaths;
    auto findVolume = [&volumePaths, volumeName](auto& path) {
      if (path.current()->GetVolume()->GetName() == volumeName) volumePaths.push_back(path);
      return true;
    };

    geo::ROOTGeometryNavigator navigator{geomanager};

    navigator.apply(findVolume);

    for (geo::GeoNodePath const& path : volumePaths) {

      //
      // find the coordinates of the volume in local coordinates
      //
      TGeoShape const* pShape = path.current()->GetVolume()->GetShape();
      auto pBox = dynamic_cast<TGeoBBox const*>(pShape);
      if (!pBox) {
        throw cet::exception("RadioGen") << "Volume '" << path.current()->GetName() << "' is a "
                                         << pShape->IsA()->GetName() << ", not a TGeoBBox.\n";
      }

      geo::Point_t const origin = geo::vect::makeFromCoords<geo::Point_t>(pBox->GetOrigin());
      geo::Vector_t const diag = {pBox->GetDX(), pBox->GetDY(), pBox->GetDZ()};

      //
      // convert to world coordinates
      //

      auto const trans = path.currentTransformation<geo::TransformationMatrix>();

      geo::Point_t min, max;
      trans.Transform(origin - diag, min);
      trans.Transform(origin + diag, max);

      //
      // add to the coordinates
      //
      cfg.x0.push_back(std::min(min.X(), max.X()));
      cfg.y0.push_back(std::min(min.Y(), max.Y()));
      cfg.z0.push_back(std::min(min.Z(), max.Z()));
      cfg.x1.push_back(std::max(min.X(), max.X()));
      cfg.y1.push_back(std::max(min.Y(), max.Y()));
      cfg.z1.push_back(std::max(min.Z(), max.Z()));

    } // for

    return volumePaths.size();
  } // addVolume()

  //____________________________________________________________________________
  // Generate radioactive decays per nuclide per volume according to the FCL parameters
  // the generator randomly samples points in a rectangular prism of space and time, and only selects those points in
  // volumes with materials that match the regexes in cfg.material.  One can use wildcards * and ? for broader matches.

  void sampleOne(RadioGenCfg const& cfg,
                 RadioGenSpectra const& spectra,
                 unsigned int i,
                 int& trackidcounter,
                 simb::MCTruth& mct,
                 TGeoManager& geomanager,
                 CLHEP::HepRandomEngine& engine)
  {
    CLHEP::RandFlat flat(engine);
    CLHEP::RandPoisson poisson(engine);

    // figure out how many decays to generate, assuming that the entire prism consists of the radioactive material.
    // we will skip over decays in other materials later.

    double rate = fabs(cfg.bq[i] * (cfg.t1[i] - cfg.t0[i]) * (cfg.x1[i] - cfg.x0[i]) *
                       (cfg.y1[i] - cfg.y0[i]) * (cfg.z1[i] - cfg.z0[i])) /
                  1.0E9;
    long ndecays = poisson.fire(rate);

    std::regex const re_material{cfg.material[i]};
    for (unsigned int idecay = 0; idecay < ndecays; idecay++) {
      // generate just one particle at a time.  Need a little recoding if a radioactive
      // decay generates multiple daughters that need simulation
      // uniformly distributed in position and time
      //
      // JStock: Leaving this as a single position for the decay products. For now I will assume they all come from the same spot.
      //
      // The order of the draws in this argument list is unspecified in C++: it is chosen by the
      // compiler. Moving them into separate statements would change the generated decays.
      TLorentzVector pos(
        cfg.x0[i] + flat.fire() * (cfg.x1[i] - cfg.x0[i]),
        cfg.y0[i] + flat.fire() * (cfg.y1[i] - cfg.y0[i]),
        cfg.z0[i] + flat.fire() * (cfg.z1[i] - cfg.z0[i]),
        (idecay == 0 && cfg.isFirstSignalSpecial) ?
          0 :
          (cfg.t0[i] + flat.fire() * (cfg.t1[i] - cfg.t0[i])));

      // discard decays that are not in the proper material
      std::string volmaterial =
        geomanager.FindNode(pos.X(), pos.Y(), pos.Z())->GetMedium()->GetMaterial()->GetName();
      if (!std::regex_match(volmaterial, re_material)) continue;

      //Moved pdgid into the next statement, so that it is localized.
      // electron=11, photon=22, alpha = 1000020040, neutron = 2112

      //JStock: Allow us to have different particles from the same decay. This requires multiple momenta.
      std::vector<std::tuple<ti_PDGID, td_Mass, TLorentzVector>>
        v_prods; //(First is for PDGID, second is mass, third is Momentum)

      if (cfg.nuclide[i] == "222Rn") // Treat 222Rn separately
      {
        double p = 0;
        double t = 0.00548952;
        td_Mass m = m_alpha;
        ti_PDGID pdgid = 1000020040; //td_Mass = double. ti_PDGID = int;
        double energy = t + m;
        double p2 = energy * energy - m * m;
        if (p2 > 0)
          p = TMath::Sqrt(p2);
        else
          p = 0;
        v_prods.emplace_back(pdgid, m, dirCalc(p, m, engine));
      } //End special case RN222
      else if (
        cfg.nuclide[i] ==
        "59Ni") { //Treat 59Ni Calibration Source separately (as I haven't made a spectrum for it, and ultimately it should be handeled with multiple particle outputs.
        double p = 0.008997;
        td_Mass m = 0;
        ti_PDGID pdgid =
          22; // td_Mas=double. ti_PDFID=int. Assigning p directly, as t=p for gammas.
        v_prods.emplace_back(pdgid, m, dirCalc(p, m, engine));
      }                                    //end special case Ni59 calibration source
      else if (cfg.nuclide[i] == "42Ar") { // Spot for special treatment of Ar42.
        double p = 0;
        double t = 0;
        td_Mass m = 0;
        ti_PDGID pdgid = 0;           //td_Mass = double. ti_PDGID = int;
        double bSelect = flat.fire(); //Make this a random number from 0 to 1.
        if (bSelect < 0.819) {        //beta channel 1. No Gamma. beta Q value 3525.22 keV
          samplespectrum(spectra, "42Ar_1", pdgid, t, m, p, engine);
          v_prods.emplace_back(pdgid, m, dirCalc(p, m, engine));
          //No gamma here.
        }
        else if (bSelect < 0.9954) { //beta channel 2. 1 Gamma (1524.6 keV). beta Q value 2000.62
          samplespectrum(spectra, "42Ar_2", pdgid, t, m, p, engine);
          v_prods.emplace_back(pdgid, m, dirCalc(p, m, engine));
          Ar42Gamma2(v_prods, engine);
        }
        else if (
          bSelect <
          0.9988) { //beta channel 3. 1 Gamma Channel. 312.6 keV + gamma 2. beta Q value 1688.02 keV
          samplespectrum(spectra, "42Ar_3", pdgid, t, m, p, engine);
          v_prods.emplace_back(pdgid, m, dirCalc(p, m, engine));
          Ar42Gamma3(v_prods, engine);
        }
        else if (
          bSelect <
          0.9993) { //beta channel 4. 2 Gamma Channels. Either 899.7 keV (i 0.052) + gamma 2 or 2424.3 keV (i 0.020). beta Q value 1100.92 keV
          samplespectrum(spectra, "42Ar_4", pdgid, t, m, p, engine);
          v_prods.emplace_back(pdgid, m, dirCalc(p, m, engine));
          Ar42Gamma4(v_prods, engine);
        }
        else { //beta channel 5. 3 gamma channels. 692.0 keV + 1228.0 keV + Gamma 2 (i 0.0033) ||OR|| 1021.2 keV + gamma 4 (i 0.0201) ||OR|| 1920.8 keV + gamma 2 (i 0.041). beta Q value 79.82 keV
          samplespectrum(spectra, "42Ar_5", pdgid, t, m, p, engine);
          v_prods.emplace_back(pdgid, m, dirCalc(p, m, engine));
          Ar42Gamma5(v_prods, engine);
        }
        //Add beta.
        //Call gamma function for beta mode.
      }
      else { //General Case.
        double p = 0;
        double t = 0;
        td_Mass m = 0;
        ti_PDGID pdgid = 0; //td_Mass = double. ti_PDGID = int;
        samplespectrum(spectra, cfg.nuclide[i], pdgid, t, m, p, engine);
        std::tuple<ti_PDGID, td_Mass, TLorentzVector> partMassMom =
          std::make_tuple(pdgid, m, dirCalc(p, m, engine));
        v_prods.push_back(partMassMom);
      } //end else (not RN or other special case

      //JStock: Modify this to now loop over the v_prods.
      for (auto prodEntry : v_prods) {
        // set track id to a negative serial number as these are all primary particles and have id <= 0
        int trackid = trackidcounter;
        ti_PDGID pdgid = std::get<0>(prodEntry);
        td_Mass m = std::get<1>(prodEntry);
        TLorentzVector pvec = std::get<2>(prodEntry);
        trackidcounter--;
        std::string primary("primary");

        // alpha particles need a little help since they're not in the TDatabasePDG table
        // // so don't rely so heavily on default arguments to the MCParticle constructor
        if (pdgid == 1000020040) {
          simb::MCParticle part(trackid, pdgid, primary, -1, m, 1);
          part.AddTrajectoryPoint(pos, pvec);
          mct.Add(part);
        } // end "If alpha"
        else {
          simb::MCParticle part(trackid, pdgid, primary);
          part.AddTrajectoryPoint(pos, pvec);
          mct.Add(part);
        } // end All standard cases.
      }   //End Loop over all particles produces in this single decay.
    }
  }

  //____________________________________________________________________________
  std::pair<double, double> defaultTimeWindow(detinfo::DetectorClocksData const& clockData,
                                              detinfo::DetectorPropertiesData const& detInfo)
  {
    // values are in simulation time scale (and therefore in [ns])
    using namespace detinfo::timescales;

    auto const& timings = detinfo::makeDetectorTimings(clockData);

    //
    // we take a number of (TPC electronics) ticks before the trigger time,
    // and we go to a number of ticks after the trigger time;
    // that shift is one readout window size
    //

    auto const trigTimeTick = timings.toTick<electronics_tick>(timings.TriggerTime());
    electronics_time_ticks const beforeTicks{-static_cast<int>(detInfo.ReadOutWindowSize())};
    electronics_time_ticks const afterTicks{detInfo.NumberTimeSamples()};

    return {double(timings.toTimeScale<simulation_time>(trigTimeTick + beforeTicks)),
            double(timings.toTimeScale<simulation_time>(trigTimeTick + afterTicks))};
  } // defaultTimeWindow()

} //end namespace evgen

namespace {

  //Calculate an arbitrary direction with a given magnitude p
  TLorentzVector dirCalc(double p, double m, CLHEP::HepRandomEngine& engine)
  {
    CLHEP::RandFlat flat(engine);
    // isotropic production angle for the decay product
    double costheta = (2.0 * flat.fire() - 1.0);
    if (costheta < -1.0) costheta = -1.0;
    if (costheta > 1.0) costheta = 1.0;
    double const sintheta = sqrt(1.0 - costheta * costheta);
    double const phi = 2.0 * M_PI * flat.fire();
    return TLorentzVector{p * sintheta * std::cos(phi),
                          p * sintheta * std::sin(phi),
                          p * costheta,
                          std::sqrt(p * p + m * m)};
  }

  // only reads those files that are on the nuclides list.  Copy information from the TGraphs to TH1D's

  void readfile(evgen::RadioGenSpectra& spectra,
                std::vector<std::string> const& nuclides,
                std::string nuclide,
                std::string const& filename,
                std::string const& PathToFile)
  {
    bool found{false};
    std::regex const re_argon{"42Ar.*"};
    for (size_t i = 0; i < nuclides.size(); i++) {
      if (
        nuclides[i] ==
        nuclide) { //This check makes sure that the nuclide we are searching for is in fact in our nuclides list. Ar42 handeled separately.
        found = true;
        break;
      } //End If nuclide is in our list. Next is the special case of Ar42
      else if (std::regex_match(nuclide, re_argon) && nuclides[i] == "42Ar") {
        found = true;
        break;
      }
    }
    if (!found) return;

    Bool_t addStatus = TH1::AddDirectoryStatus();
    TH1::AddDirectory(
      kFALSE); // cloned histograms go in memory, and aren't deleted when files are closed.
    // be sure to restore this state when we're out of the routine.

    spectra.spectrumname.push_back(nuclide);
    // PHLEX-TRANSITIONAL: the search path comes from the job's environment
    cet::search_path sp("FW_SEARCH_PATH");
    std::string fn2 = PathToFile;
    fn2 += filename;
    std::string fullname;
    sp.find_file(fn2, fullname);
    struct stat sb;
    if (fullname.empty() || stat(fullname.c_str(), &sb) != 0)
      throw cet::exception("RadioGen")
        << "Input spectrum file " << fn2 << " not found in FW_SEARCH_PATH!\n";

    TFile f(fullname.c_str(), "READ");
    TGraph* alphagraph = (TGraph*)f.Get("Alphas");
    TGraph* betagraph = (TGraph*)f.Get("Betas");
    TGraph* gammagraph = (TGraph*)f.Get("Gammas");
    TGraph* neutrongraph = (TGraph*)f.Get("Neutrons");

    if (alphagraph) {
      int np = alphagraph->GetN();
      double* y = alphagraph->GetY();
      std::string name;
      name = "RadioGen_";
      name += nuclide;
      name += "_Alpha";
      auto alphahist = std::make_unique<TH1D>(name.c_str(), "Alpha Spectrum", np, 0, np);
      for (int i = 0; i < np; i++) {
        alphahist->SetBinContent(i + 1, y[i]);
        alphahist->SetBinError(i + 1, 0);
      }
      spectra.alphaintegral.push_back(alphahist->Integral());
      spectra.alphaspectrum.push_back(move(alphahist));
    }
    else {
      spectra.alphaintegral.push_back(0);
      spectra.alphaspectrum.push_back(nullptr);
    }

    if (betagraph) {
      int np = betagraph->GetN();

      double* y = betagraph->GetY();
      std::string name;
      name = "RadioGen_";
      name += nuclide;
      name += "_Beta";
      auto betahist = std::make_unique<TH1D>(name.c_str(), "Beta Spectrum", np, 0, np);
      for (int i = 0; i < np; i++) {
        betahist->SetBinContent(i + 1, y[i]);
        betahist->SetBinError(i + 1, 0);
      }
      spectra.betaintegral.push_back(betahist->Integral());
      spectra.betaspectrum.push_back(move(betahist));
    }
    else {
      spectra.betaintegral.push_back(0);
      spectra.betaspectrum.push_back(nullptr);
    }

    if (gammagraph) {
      int np = gammagraph->GetN();
      double* y = gammagraph->GetY();
      std::string name;
      name = "RadioGen_";
      name += nuclide;
      name += "_Gamma";
      auto gammahist = std::make_unique<TH1D>(name.c_str(), "Gamma Spectrum", np, 0, np);
      for (int i = 0; i < np; i++) {
        gammahist->SetBinContent(i + 1, y[i]);
        gammahist->SetBinError(i + 1, 0);
      }
      spectra.gammaintegral.push_back(gammahist->Integral());
      spectra.gammaspectrum.push_back(move(gammahist));
    }
    else {
      spectra.gammaintegral.push_back(0);
      spectra.gammaspectrum.push_back(nullptr);
    }

    if (neutrongraph) {
      int np = neutrongraph->GetN();
      double* y = neutrongraph->GetY();
      std::string name;
      name = "RadioGen_";
      name += nuclide;
      name += "_Neutron";
      auto neutronhist = std::make_unique<TH1D>(name.c_str(), "Neutron Spectrum", np, 0, np);
      for (int i = 0; i < np; i++) {
        neutronhist->SetBinContent(i + 1, y[i]);
        neutronhist->SetBinError(i + 1, 0);
      }
      spectra.neutronintegral.push_back(neutronhist->Integral());
      spectra.neutronspectrum.push_back(move(neutronhist));
    }
    else {
      spectra.neutronintegral.push_back(0);
      spectra.neutronspectrum.push_back(nullptr);
    }

    f.Close();
    TH1::AddDirectory(addStatus);

    double total = spectra.alphaintegral.back() + spectra.betaintegral.back() +
                   spectra.gammaintegral.back() + spectra.neutronintegral.back();
    if (total > 0) {
      spectra.alphaintegral.back() /= total;
      spectra.betaintegral.back() /= total;
      spectra.gammaintegral.back() /= total;
      spectra.neutronintegral.back() /= total;
    }
  }

  void samplespectrum(evgen::RadioGenSpectra const& spectra,
                      std::string nuclide,
                      int& itype,
                      double& t,
                      double& m,
                      double& p,
                      CLHEP::HepRandomEngine& engine)
  {
    CLHEP::RandFlat flat(engine);

    int inuc = -1;
    for (size_t i = 0; i < spectra.spectrumname.size(); i++) {
      if (nuclide == spectra.spectrumname[i]) {
        inuc = i;
        break;
      }
    }
    if (inuc == -1) {
      t = 0; // throw an exception in the future
      itype = 0;
      throw cet::exception("RadioGen") << "Ununderstood nuclide:  " << nuclide << "\n";
    }

    double rtype = flat.fire();

    itype = -1;
    m = 0;
    p = 0;
    for (
      int itry = 0; itry < 10;
      itry++) // maybe a tiny normalization issue with a sum of 0.99999999999 or something, so try a few times.
    {
      if (rtype <= spectra.alphaintegral[inuc] && spectra.alphaspectrum[inuc] != nullptr) {
        itype = 1000020040; // alpha
        m = m_alpha;
        t = samplefromth1d(*spectra.alphaspectrum[inuc], engine) / 1000000.0;
      }
      else if (rtype <= spectra.alphaintegral[inuc] + spectra.betaintegral[inuc] &&
               spectra.betaspectrum[inuc] != nullptr) {
        itype = 11; // beta
        m = m_e;
        t = samplefromth1d(*spectra.betaspectrum[inuc], engine) / 1000000.0;
      }
      else if (rtype <= spectra.alphaintegral[inuc] + spectra.betaintegral[inuc] +
                          spectra.gammaintegral[inuc] &&
               spectra.gammaspectrum[inuc] != nullptr) {
        itype = 22; // gamma
        m = 0;
        t = samplefromth1d(*spectra.gammaspectrum[inuc], engine) / 1000000.0;
      }
      else if (spectra.neutronspectrum[inuc] != nullptr) {
        itype = 2112;
        m = m_neutron;
        t = samplefromth1d(*spectra.neutronspectrum[inuc], engine) / 1000000.0;
      }
      if (itype >= 0) break;
    }
    if (itype == -1) {
      throw cet::exception("RadioGen")
        << "Normalization problem with nuclide:  " << nuclide << "\n";
    }
    double e = t + m;
    p = e * e - m * m;
    if (p >= 0) { p = TMath::Sqrt(p); }
    else {
      p = 0;
    }
  }

  // this is just a copy of TH1::GetRandom that uses the art-managed CLHEP random number generator instead of gRandom
  // and a better handling of negative bin contents

  double samplefromth1d(TH1D const& hist, CLHEP::HepRandomEngine& engine)
  {
    CLHEP::RandFlat flat(engine);

    int nbinsx = hist.GetNbinsX();
    std::vector<double> partialsum;
    partialsum.resize(nbinsx + 1);
    partialsum[0] = 0;

    for (int i = 1; i <= nbinsx; i++) {
      double hc = hist.GetBinContent(i);
      if (hc < 0)
        throw cet::exception("RadioGen") << "Negative bin:  " << i << " " << hist.GetName() << "\n";
      partialsum[i] = partialsum[i - 1] + hc;
    }
    double integral = partialsum[nbinsx];
    if (integral == 0) return 0;
    // normalize to unit sum
    for (int i = 1; i <= nbinsx; i++)
      partialsum[i] /= integral;

    double r1 = flat.fire();
    int ibin = TMath::BinarySearch(nbinsx, &(partialsum[0]), r1);
    Double_t x = hist.GetBinLowEdge(ibin + 1);
    if (r1 > partialsum[ibin]) {
      x += hist.GetBinWidth(ibin + 1) * (r1 - partialsum[ibin]) /
           (partialsum[ibin + 1] - partialsum[ibin]);
    }
    return x;
  }

  //Ar42 uses BNL tables for K-42 from Aug 2017
  //beta channel 1. No Gamma. beta Q value 3525.22 keV
  //beta channel 2. 1 Gamma (1524.6 keV). beta Q value 2000.62
  //beta channel 3. 1 Gamma Channel. 312.6 keV + gamma 2. beta Q value 1688.02 keV
  //beta channel 4. 2 Gamma Channels. Either 899.7 keV (i 0.052) + gamma 2 or 2424.3 keV (i 0.020). beta Q value 1100.92 keV
  //beta channel 5. 3 gamma channels. 692.0 keV + 1228.0 keV + Gamma 2 (i 0.0033) ||OR|| 1021.2 keV + gamma 4 (i 0.0201) ||OR|| 1920.8 keV + gamma 2 (i 0.041). beta Q value 79.82 keV
  //No Ar42Gamma1 as beta channel 1 does not produce a dexcitation gamma.
  void Ar42Gamma2(std::vector<std::tuple<ti_PDGID, td_Mass, TLorentzVector>>& v_prods,
                  CLHEP::HepRandomEngine& engine)
  {
    ti_PDGID pdgid = 22;
    td_Mass m = 0.0;                       //we are writing gammas
    std::vector<double> vd_p = {.0015246}; //Momentum in GeV
    for (auto p : vd_p) {
      v_prods.emplace_back(pdgid, m, dirCalc(p, m, engine));
    }
  }

  void Ar42Gamma3(std::vector<std::tuple<ti_PDGID, td_Mass, TLorentzVector>>& v_prods,
                  CLHEP::HepRandomEngine& engine)
  {
    ti_PDGID pdgid = 22;
    td_Mass m = 0.0; //we are writing gammas
    std::vector<double> vd_p = {.0003126};
    for (auto p : vd_p) {
      v_prods.emplace_back(pdgid, m, dirCalc(p, m, engine));
    }
    Ar42Gamma2(v_prods, engine);
  }

  void Ar42Gamma4(std::vector<std::tuple<ti_PDGID, td_Mass, TLorentzVector>>& v_prods,
                  CLHEP::HepRandomEngine& engine)
  {
    CLHEP::RandFlat flat(engine);
    ti_PDGID pdgid = 22;
    td_Mass m = 0.0; //we are writing gammas
    double chan1 = (0.052 / (0.052 + 0.020));
    if (flat.fire() < chan1) {
      std::vector<double> vd_p = {.0008997}; //Momentum in GeV
      for (auto p : vd_p) {
        v_prods.emplace_back(pdgid, m, dirCalc(p, m, engine));
      }
      Ar42Gamma2(v_prods, engine);
    }
    else {
      std::vector<double> vd_p = {.0024243}; //Momentum in GeV
      for (auto p : vd_p) {
        v_prods.emplace_back(pdgid, m, dirCalc(p, m, engine));
      }
    }
  }

  void Ar42Gamma5(std::vector<std::tuple<ti_PDGID, td_Mass, TLorentzVector>>& v_prods,
                  CLHEP::HepRandomEngine& engine)
  {
    CLHEP::RandFlat flat(engine);
    ti_PDGID pdgid = 22;
    td_Mass m = 0.0; //we are writing gammas
    double chan1 = (0.0033 / (0.0033 + 0.0201 + 0.041));
    double chan2 = (0.0201 / (0.0033 + 0.0201 + 0.041));
    double chanPick = flat.fire();
    if (chanPick < chan1) {
      std::vector<double> vd_p = {0.000692, 0.001228}; //Momentum in GeV
      for (auto p : vd_p) {
        v_prods.emplace_back(pdgid, m, dirCalc(p, m, engine));
      }
      Ar42Gamma2(v_prods, engine);
    }
    else if (chanPick < (chan1 + chan2)) {
      std::vector<double> vd_p = {0.0010212}; //Momentum in GeV
      for (auto p : vd_p) {
        v_prods.emplace_back(pdgid, m, dirCalc(p, m, engine));
      }
      Ar42Gamma4(v_prods, engine);
    }
    else {
      std::vector<double> vd_p = {0.0019208}; //Momentum in GeV
      for (auto p : vd_p) {
        v_prods.emplace_back(pdgid, m, dirCalc(p, m, engine));
      }
      Ar42Gamma2(v_prods, engine);
    }
  }

  // phase space generator for beta decay -- keep it as a comment in case we ever want to revive it

  // double betaphasespace(double mass, double q) // older parameterization.
  //{
  //  CLHEP::RandFlat     flat(engine);
  //  double p = 0;
  //  double mi = mass+q+m_e;
  //  TLorentzVector p0(0,0,0,mi);      // pre-decay four-vector
  //  double masses[3] = {0,m_e,mass};  // neutrino, electron, nucleus
  //  rg.SetDecay(p0,3,masses);         // const double gevperamu = 0.931494061; TGenPhaseSpace rg;
  //  double wmax = rg.GetWtMax();
  //  for (int igen=0;igen<1000;igen++)   // cap the retries at 1000
  //    {
  //      double weight = rg.Generate();  // want to unweight these if possible
  //      TLorentzVector *e4v = rg.GetDecay(1);  // get electron four-vector
  //      p = e4v->P();
  //  if (weight >= wmax * flat.fire()) break;
  //   }
  //return p;
  //}

} // local namespace
