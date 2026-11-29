#include "brokernel/brokernel_c.h"

int brokernel_c_header_smoke(void) {
    return brokernel_version_major() == BROKERNEL_VERSION_MAJOR ? 0 : 1;
}
