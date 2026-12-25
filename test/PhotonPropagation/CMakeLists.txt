# ======================================================================
#
# Testing
#
# ======================================================================

cet_test(isValidLibraryData_test USE_BOOST_UNIT
  LIBRARIES PRIVATE
  larsim::PhotonMappingTransformations
)

cet_test(PDFastSimPVSAlg_test USE_BOOST_UNIT
  LIBRARIES PRIVATE
  larsim::PhotonPropagation
  lardataobj::Simulation
  CLHEP::Random
)
