cet_test(CORSIKAGenAlg_test USE_BOOST_UNIT
  LIBRARIES PRIVATE
  larsim::EventGenerator_CORSIKA
  nusimdata::SimulationBase
  cetlib_except::cetlib_except
  CLHEP::Random
  ROOT::Core
  ROOT::EG
  ROOT::Physics
  SQLite::SQLite3
)
