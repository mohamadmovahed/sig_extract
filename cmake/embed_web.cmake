# Embeds INPUT_FILE into OUTPUT_FILE as a C++ raw string literal
file(READ "${INPUT_FILE}" HTML_CONTENT)

get_filename_component(OUT_DIR "${OUTPUT_FILE}" DIRECTORY)
file(MAKE_DIRECTORY "${OUT_DIR}")

set(DELIM "SIGEX_HTML_9f3c")
file(WRITE "${OUTPUT_FILE}"
"#pragma once\n"
"#include <string_view>\n\n"
"namespace sig_extract {\n"
"inline constexpr std::string_view kIndexHtml = R\"${DELIM}(${HTML_CONTENT})${DELIM}\";\n"
"} // namespace sig_extract\n"
)
