////////////////////////////////////////////////////////////////////////
/// \file  RequireGenieEnv.h
/// \brief Test fixture: fail with a clear message if GENIE's data cannot be found
///
/// Particle masses come from GENIE's PDGLibrary, which reads its table and
/// configuration from $GENIE. Without them GENIE calls exit(78) from inside
/// the first particle or interaction that a test builds.
////////////////////////////////////////////////////////////////////////

#ifndef LARSIM_TEST_EVENTGENERATOR_GENIE_REQUIREGENIEENV_H
#define LARSIM_TEST_EVENTGENERATOR_GENIE_REQUIREGENIEENV_H

#include "boost/test/unit_test.hpp"

#include <cstdlib>
#include <fstream>
#include <string>

struct RequireGenieEnv {
  RequireGenieEnv()
  {
    char const* genieDir = std::getenv("GENIE");
    BOOST_REQUIRE_MESSAGE(genieDir && *genieDir,
                          "$GENIE is not set. Set up the genie product before running this test.");

    std::string const base{genieDir};
    std::string const table = base + "/data/evgen/catalogues/pdg/genie_pdg_table.txt";
    std::string const config = base + "/config/CommonParam.xml";
    BOOST_REQUIRE_MESSAGE(std::ifstream{table}.good(), "cannot read " << table);
    BOOST_REQUIRE_MESSAGE(std::ifstream{config}.good(), "cannot read " << config);
  }
};

#endif // LARSIM_TEST_EVENTGENERATOR_GENIE_REQUIREGENIEENV_H
