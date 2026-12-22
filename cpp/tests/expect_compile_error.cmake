# cmake -DCOMMAND=<compiler and arguments> -DEXPECTED=<regex> -P expect_compile_error.cmake
# Passes only when the compiler exits non-zero and its output matches EXPECTED.
execute_process(COMMAND ${COMMAND} RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE output)
if(status EQUAL 0)
    message(FATAL_ERROR "The compiler accepted the source; expected a diagnostic matching: ${EXPECTED}")
endif()
if(REJECT AND output MATCHES "${REJECT}")
    message(FATAL_ERROR "Unexpected diagnostic matching: ${REJECT}\n${output}")
endif()
if(NOT output MATCHES "${EXPECTED}")
    message(FATAL_ERROR "The compiler failed (${status}) without a diagnostic matching: ${EXPECTED}\n${output}")
endif()
