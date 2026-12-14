$ErrorActionPreference = "Stop"

$debugCpp = "C:\OpenBrain\llama.cpp\common\debug.cpp"
if (!(Test-Path $debugCpp)) { throw "Could not find $debugCpp" }

$source = Get-Content -Raw -LiteralPath $debugCpp
if ($source.Contains("OPENBRAIN_TENSOR_DUMP_DIR")) {
    Write-Host "OpenBrain tensor export patch is already present." -ForegroundColor Yellow
    exit 0
}

$backup = "$debugCpp.openbrain-backup"
Copy-Item -LiteralPath $debugCpp -Destination $backup -Force
$nl = [Environment]::NewLine

$oldIncludes = "#include <cmath>" + $nl + "#include <regex>" + $nl + "#include <string>" + $nl + "#include <vector>"
$newIncludes = $oldIncludes + $nl + "#include <cstdlib>" + $nl + "#include <filesystem>" + $nl + "#include <fstream>" + $nl + "#include <algorithm>" + $nl + "#include <cctype>"
if (!$source.Contains($oldIncludes)) { throw "Unexpected include block. Backup saved at $backup; source not modified." }
$source = $source.Replace($oldIncludes, $newIncludes)

$source = $source.Replace(
    "    bool                    abort_on_nan{false};",
    "    bool                    abort_on_nan{false};" + $nl + "    std::string             dump_dir;" + $nl + "    size_t                  dump_index{0};"
)
$source = $source.Replace(
    "    pimpl->abort_on_nan = abort_on_nan;",
    "    pimpl->abort_on_nan = abort_on_nan;" + $nl + "    if (const char * dump_dir = std::getenv(""OPENBRAIN_TENSOR_DUMP_DIR"")) {" + $nl + "        pimpl->dump_dir = dump_dir;" + $nl + "    }"
)
if (!$source.Contains("dump_index{0}") -or !$source.Contains("pimpl->dump_dir = dump_dir;")) {
    Copy-Item $backup $debugCpp -Force
    throw "Could not patch callback state/configuration. Original file restored."
}

$helper = @'
static void common_debug_dump_tensor(
        const uint8_t * data,
        ggml_type type,
        const ggml_tensor * t,
        const std::string & dump_dir,
        size_t dump_index) {
    if (dump_dir.empty()) {
        return;
    }

    std::error_code ec;
    std::filesystem::create_directories(dump_dir, ec);
    if (ec) {
        LOG("OpenBrain tensor export: cannot create directory '%s': %s\n",
            dump_dir.c_str(), ec.message().c_str());
        return;
    }

    std::string safe_name = t->name;
    std::replace_if(safe_name.begin(), safe_name.end(),
        [](char c) { return !(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_'); }, '_');

    char file_name[256];
    snprintf(file_name, sizeof(file_name), "tensor-%06zu-%s.f32", dump_index, safe_name.c_str());
    const auto tensor_path = std::filesystem::path(dump_dir) / file_name;

    std::ofstream binary(tensor_path, std::ios::binary);
    if (!binary) {
        LOG("OpenBrain tensor export: cannot open '%s'\n", tensor_path.string().c_str());
        return;
    }

    // Export in GGML axis order (i3, i2, i1, i0), converting supported
    // scalar tensor types to contiguous float32 values.
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    const float value = common_ggml_get_float_value(data, type, t->nb, i0, i1, i2, i3);
                    binary.write(reinterpret_cast<const char *>(&value), sizeof(value));
                }
            }
        }
    }
    binary.close();
    if (!binary) {
        LOG("OpenBrain tensor export: write failed for '%s'\n", tensor_path.string().c_str());
        return;
    }

    const auto manifest_path = std::filesystem::path(dump_dir) / "manifest.jsonl";
    std::ofstream manifest(manifest_path, std::ios::app);
    if (manifest) {
        manifest << "{\\"file\\":\\"" << file_name
                 << "\\",\\"tensor\\":\\"" << t->name
                 << "\\",\\"source_type\\":\\"" << ggml_type_name(type)
                 << "\\",\\"export_type\\":\\"float32\\",\\"shape\\":["
                 << t->ne[0] << "," << t->ne[1] << "," << t->ne[2] << "," << t->ne[3]
                 << "],\\"element_count\\":"
                 << (t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3])
                 << ",\\"layout\\":\\"i3,i2,i1,i0\\"}\n";
    }
    LOG("OpenBrain tensor export: wrote %s\n", tensor_path.string().c_str());
}

'@

$marker = "bool common_debug_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {"
if (!$source.Contains($marker)) { Copy-Item $backup $debugCpp -Force; throw "Could not find callback insertion point. Original file restored." }
$source = $source.Replace($marker, $helper + $marker)

$old = @'
    if (!ggml_is_quantized(t->type) && matches_filter) {
        uint8_t * data = is_host ? (uint8_t *) t->data : pimpl->data.data();
        common_debug_print_tensor(data, t->type, t->ne, t->nb, 3, pimpl->abort_on_nan);
    }
'@
$new = @'
    if (!ggml_is_quantized(t->type) && matches_filter) {
        uint8_t * data = is_host ? (uint8_t *) t->data : pimpl->data.data();
        if (!pimpl->dump_dir.empty()) {
            common_debug_dump_tensor(data, t->type, t, pimpl->dump_dir, pimpl->dump_index++);
        }
        common_debug_print_tensor(data, t->type, t->ne, t->nb, 3, pimpl->abort_on_nan);
    }
'@
if (!$source.Contains($old)) { Copy-Item $backup $debugCpp -Force; throw "Could not find tensor-print block. Original file restored." }
$source = $source.Replace($old, $new)

Set-Content -LiteralPath $debugCpp -Value $source -Encoding utf8
Write-Host "Patched common/debug.cpp. Backup: $backup" -ForegroundColor Green
Write-Host "Tensor exports are enabled by setting OPENBRAIN_TENSOR_DUMP_DIR before running llama-debug."
