# Characterization tests of the nucleon decay algorithm (NucleonDecayAlg).
# makeMCTruth and simulateDecay need $GENIE at run time; the tests fail if it is missing.

cet_test(NucleonDecayAlg_sampleVertex_test USE_BOOST_UNIT
  LIBRARIES PRIVATE
  larsim::EventGenerator_GENIE
  CLHEP::Random
)

# Links only the algorithm library, so that running it also exercises its link list
cet_test(NucleonDecayAlg_makeMCTruth_test USE_BOOST_UNIT
  LIBRARIES PRIVATE
  larsim::EventGenerator_GENIE
)

# log4cpp: GENIE's EventRecordVisitorI.h reaches log4cpp headers
cet_test(NucleonDecayAlg_simulateDecay_test USE_BOOST_UNIT
  LIBRARIES PRIVATE
  larsim::EventGenerator_GENIE
  log4cpp::log4cpp
)
