# ======================================================================
#
# Testing
#
# ======================================================================

cet_test(isValidLibraryData_test USE_BOOST_UNIT
  LIBRARIES PRIVATE
  larsim::PhotonMappingTransformations
)

cet_test(PDFastSimPARAlg_test USE_BOOST_UNIT
  LIBRARIES PRIVATE
  larsim::PhotonPropagation_PDFastSimPARAlg
  lardataobj::Simulation
  larcoreobj::geo_vectors
  CLHEP::Random
)
