[CmdletBinding()]
param(
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repository = 'https://github.com/ggml-org/llama.cpp.git'
$modelsConfigPath = Join-Path $PSScriptRoot '..\configs\models.yaml'
$distro = (& python -c 'import pathlib,sys,yaml; print(yaml.safe_load(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))["extension_runtime"]["distro"])' $modelsConfigPath).Trim()
if ($LASTEXITCODE -ne 0 -or $distro -ne 'Ubuntu-bench') {
    throw "Qwen3.8 setup requires configs/models.yaml extension_runtime.distro=Ubuntu-bench"
}
$tag = 'b10588'
$commit = '70adb1b4cea5ee39f867792c78dc59320921eda7'
$sourcePath = '/home/benchmark-user/llm-bench/llama.cpp-qwen38-b10588'
$buildPath = "$sourcePath/build"
$binaryPath = "$buildPath/bin/llama-server"
$cmakeArgs = @(
    '-S', $sourcePath,
    '-B', $buildPath,
    '-DCMAKE_BUILD_TYPE=Release',
    '-DGGML_CUDA=ON',
    '-DCMAKE_CUDA_ARCHITECTURES=89'
)
$contract = [ordered]@{
    mode = 'dry-run'
    wsl_distro = $distro
    repository = $repository
    tag = $tag
    commit = $commit
    source_path = $sourcePath
    build_path = $buildPath
    binary_path = $binaryPath
    cmake_args = $cmakeArgs
    source_must_be_clean = $true
    existing_build_policy = 'verify-cache-and-binary-version'
}

if ($DryRun) {
    $contract | ConvertTo-Json -Compress
    exit 0
}

# This is a literal, pinned bash program: no caller-provided text is interpolated
# into it.  It deliberately refers only to the Qwen3.8 source/build paths and
# never to the legacy llama.cpp tree, build directory, or binary.
$bashProgram = @'
set -euo pipefail
repository='https://github.com/ggml-org/llama.cpp.git'
tag='b10588'
commit='70adb1b4cea5ee39f867792c78dc59320921eda7'
source_path='/home/benchmark-user/llm-bench/llama.cpp-qwen38-b10588'
build_path='/home/benchmark-user/llm-bench/llama.cpp-qwen38-b10588/build'
binary_path='/home/benchmark-user/llm-bench/llama.cpp-qwen38-b10588/build/bin/llama-server'
export PATH=/usr/local/cuda/bin:$PATH

if [ -e "$source_path" ] && [ ! -d "$source_path/.git" ]; then
    printf '%s\n' "refusing non-git engine source path: $source_path" >&2
    exit 1
fi
if [ ! -e "$source_path" ]; then
    mkdir -p -- "$(dirname -- "$source_path")"
    git clone --no-checkout "$repository" "$source_path"
fi

if [ -n "$(git -C "$source_path" status --porcelain --untracked-files=all)" ]; then
    printf '%s\n' "refusing dirty engine source tree: $source_path" >&2
    exit 1
fi

origin="$(git -C "$source_path" remote get-url origin)"
if [ "$origin" != "$repository" ]; then
    printf '%s\n' "refusing unexpected engine origin: $origin" >&2
    exit 1
fi
git -C "$source_path" fetch --force --tags origin "refs/tags/$tag:refs/tags/$tag"
git -C "$source_path" checkout --detach "refs/tags/$tag"
head_commit="$(git -C "$source_path" rev-parse HEAD)"
if [ "$head_commit" != "$commit" ]; then
    printf '%s\n' "engine tag $tag resolved to $head_commit, expected $commit" >&2
    exit 1
fi

if [ -e "$build_path" ]; then
    cache="$build_path/CMakeCache.txt"
    if [ ! -f "$cache" ]; then
        printf '%s\n' "refusing uninventoryable existing build directory: $build_path" >&2
        exit 1
    fi
    grep -Fx "CMAKE_HOME_DIRECTORY:INTERNAL=$source_path" "$cache" >/dev/null || {
        printf '%s\n' "refusing build configured from another source tree: $build_path" >&2
        exit 1
    }
    grep -Fx 'CMAKE_BUILD_TYPE:STRING=Release' "$cache" >/dev/null || {
        printf '%s\n' "refusing non-Release existing build: $build_path" >&2
        exit 1
    }
    grep -Fx 'GGML_CUDA:BOOL=ON' "$cache" >/dev/null || {
        printf '%s\n' "refusing existing build without GGML_CUDA=ON: $build_path" >&2
        exit 1
    }
    grep -E '^CMAKE_CUDA_ARCHITECTURES:[^=]+=89$' "$cache" >/dev/null || {
        printf '%s\n' "refusing existing build without CUDA architecture 89: $build_path" >&2
        exit 1
    }
    if [ -e "$binary_path" ]; then
        version_line="$("$binary_path" --version 2>&1 | head -n 1)"
        case "$version_line" in
            *"build 10588"*"commit 70adb1b4c"*) ;;
            *)
                printf '%s\n' "refusing stale existing llama-server: $version_line" >&2
                exit 1
                ;;
        esac
    fi
fi

cmake -S "$source_path" -B "$build_path" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "$build_path" --config Release --target llama-server -j "$(nproc)"
test -x "$binary_path"
version_line="$("$binary_path" --version 2>&1 | head -n 1)"
case "$version_line" in
    *"build 10588"*"commit 70adb1b4c"*) ;;
    *)
        printf '%s\n' "built llama-server does not match pinned revision: $version_line" >&2
        exit 1
        ;;
esac
'@

& wsl.exe -d $distro -e bash -lc $bashProgram
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
