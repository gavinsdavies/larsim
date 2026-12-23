# The art libraries are needed only to provide LArPropertiesService, which the constructor of
# larg4::ISCalc looks up. lardataobj::Simulation is linked here because the algorithm library
# links it PRIVATE although its header includes it.
cet_test(IonAndScintAlg_test USE_BOOST_UNIT
  LIBRARIES PRIVATE
  larsim::IonizationScintillation
  lardata::LArPropertiesService
  lardataalg::DetectorInfo
  lardataobj::Simulation
  larevt::SpaceCharge
  larcorealg::Geometry
  larcoreobj::geo_vectors
  art::Framework_Services_Registry
  art::Utilities
  fhiclcpp::fhiclcpp
)
