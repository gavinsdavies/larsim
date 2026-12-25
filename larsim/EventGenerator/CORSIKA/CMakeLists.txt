cet_make_library(SOURCE CORSIKAGenAlg.cxx
  LIBRARIES
  PUBLIC
  nusimdata::SimulationBase
  ROOT::Core
  PRIVATE
  cetlib_except::cetlib_except
  ROOT::EG
  ROOT::Physics
  CLHEP::Random
  SQLite::SQLite3
)

cet_build_plugin(CORSIKAGen art::EDProducer
  LIBRARIES PRIVATE
  larsim::EventGenerator_CORSIKA
  larcore::Geometry_Geometry_service
  larcorealg::Geometry
  larcoreobj::SummaryData
  nurandom::RandomUtils_NuRandomService_service
  nusimdata::SimulationBase
  art::Framework_Principal
  art::Framework_Services_Registry
  messagefacility::MF_MessageLogger
  fhiclcpp::fhiclcpp
  ifdh::ifdh
  messagefacility::MF_MessageLogger
  ROOT::Core
  ROOT::EG
  CLHEP::Random
  SQLite::SQLite3
)

install_headers()
install_fhicl()
install_source()
