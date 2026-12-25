cmake_minimum_required(VERSION 3.18)
project(lx_woa910_cpu LANGUAGES CXX)
set(CANN "$ENV{ASCEND_HOME_PATH}")
set(DBG "${CANN}/tools/cpudebug")
set(TIK "${CANN}/compiler/tikcpp/tikcfw")
set(API "${CANN}/compiler/ascendc/include/highlevel_api")
add_executable(woa_cpu main.cpp)
target_include_directories(woa_cpu PRIVATE "${DBG}/include" "${CANN}/include"
  "${TIK}" "${TIK}/impl" "${TIK}/interface" "${API}/lib" "${API}/impl"
  "${API}/lib/matmul" "${CANN}/include/base")
target_link_directories(woa_cpu PRIVATE "${DBG}/lib64" "${DBG}/lib64/Ascend910_9382"
  "${CANN}/tools/simulator/Ascend910_9382/lib" "${CANN}/lib64")
target_compile_features(woa_cpu PRIVATE cxx_std_17)
target_compile_options(woa_cpu PRIVATE -O1 -w)
target_compile_definitions(woa_cpu PRIVATE __CCE_AICORE__=220 __DAV_C220__ __NPU_ARCH__=2201
  _GLIBCXX_USE_CXX11_ABI=0 __CCE_KT_TEST__=1 ASCENDC_CPU_DEBUG=1
  LX_CHUNK=${CHUNK} LX_STAGES=${STAGES} LX_NK=${NK})
target_link_libraries(woa_cpu PRIVATE -Wl,--no-as-needed c_sec pem_davinci cpudebug
  cpudebug_stubreg cpudebug_cceprint cpudebug_npuchk -Wl,--as-needed)
