#!/bin/bash
set +e
echo "============ STAGE 0: cleanup empty OpenCheetah/ ==========="
rm -rf /root/OpenCheetah
ls -la /root/ | grep -i cheetah

echo ""
echo "============ STAGE 1: probe OpenCheetah cmake state ==========="
cd /root/OpenCheetah-main
ls build/
echo ""
grep -E "BUILD_NETWORKS|networks|CMAKE_BUILD_TYPE" build/CMakeCache.txt 2>/dev/null | head -10
echo ""
echo "--- top-level CMakeLists option flags ---"
grep -nE "option\(|BUILD_NETWORKS|add_subdirectory" CMakeLists.txt 2>/dev/null | head -20
echo ""
echo "--- SCI subdir CMakeLists ---"
grep -nE "BUILD_NETWORKS|add_subdirectory" SCI/CMakeLists.txt 2>/dev/null | head -10

echo ""
echo "============ STAGE 2: try in-place build of resnet50-SCI_HE ==========="
cd /root/OpenCheetah-main/build
# is networks enabled?
if grep -q "BUILD_NETWORKS:BOOL=ON" CMakeCache.txt 2>/dev/null; then
  echo "BUILD_NETWORKS already ON; just make"
elif [ -d SCI/build ]; then
  echo "There is a nested SCI/build — let's look there"
  ls SCI/build/bin 2>/dev/null
fi
# Try targeting it directly
echo ""
echo "--- attempt 1: make resnet50-SCI_HE in main build ---"
time make resnet50-SCI_HE -j8 2>&1 | tail -15
ls -lh bin/resnet50-SCI_HE 2>/dev/null
echo ""
echo "If above failed, try via SCI subdir:"
ls SCI/build/bin/resnet50-SCI_HE 2>/dev/null

echo ""
echo "============ STAGE 3: HELiKs setup ==========="
# Eigen3 system pkg
apt-get install -y -qq libeigen3-dev 2>&1 | tail -2
ls /usr/lib/cmake/eigen3/Eigen3Config.cmake 2>/dev/null && echo "Eigen3 system OK"

# Clone HELiKs
mkdir -p /root/heliks_probe
cd /root/heliks_probe
if [ -d HELiKs/.git ]; then
  echo "HELiKs already cloned"
else
  git clone --depth 1 https://github.com/shashankballa/HELiKs.git 2>&1 | tail -3
fi
cd HELiKs
ls -la SCI/extern/ 2>/dev/null

# Clone SEAL 4.0.0 separately (avoid gitlab eigen submodule)
if [ -d SCI/extern/SEAL/CMakeLists.txt ] || [ -f SCI/extern/SEAL/CMakeLists.txt ]; then
  echo "SEAL extern OK"
else
  rm -rf SCI/extern/SEAL
  cd SCI/extern
  git clone --depth 1 --branch v4.0.0 https://github.com/microsoft/SEAL.git 2>&1 | tail -3
  cd SEAL
  git submodule update --init --recursive 2>&1 | tail -5
  cd /root/heliks_probe/HELiKs
fi

# Patch CMakeLists for Eigen3 system path
cd /root/heliks_probe/HELiKs/SCI
[ -f src/CMakeLists.txt.bak_eigen ] || cp src/CMakeLists.txt src/CMakeLists.txt.bak_eigen
sed -i 's| NO_DEFAULT_PATH)|)|g' src/CMakeLists.txt
echo "--- CMakeLists patch diff ---"
diff src/CMakeLists.txt.bak_eigen src/CMakeLists.txt | head -8

# Build SEAL 4.0
echo ""
echo "============ STAGE 4: build SEAL 4.0.0 (with HEXL) ==========="
SEAL_INSTALL=/root/heliks_probe/HELiKs/SCI/build
mkdir -p $SEAL_INSTALL
cd /root/heliks_probe/HELiKs/SCI/extern/SEAL
mkdir -p build && cd build
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DSEAL_USE_INTEL_HEXL=ON \
  -DSEAL_THROW_ON_TRANSPARENT_CIPHERTEXT=OFF \
  -DCMAKE_INSTALL_PREFIX=$SEAL_INSTALL \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DSEAL_BUILD_DEPS=ON 2>&1 | tail -10
echo ""
time cmake --build . --parallel 8 2>&1 | tail -5
cmake --install . 2>&1 | tail -3

echo ""
echo "============ STAGE 5: build SCI / conv-HE / resnet50-HE ==========="
cd /root/heliks_probe/HELiKs/SCI
mkdir -p build_main && cd build_main
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_NETWORKS=ON \
  -DBUILD_TESTS=ON \
  -DCMAKE_INSTALL_PREFIX=./install \
  -DCMAKE_PREFIX_PATH="$SEAL_INSTALL;/usr/lib/cmake/eigen3" 2>&1 | tail -10
echo ""
echo "--- make ---"
time make resnet50-HE conv-HE resnet50-OT -j8 2>&1 | tail -10
ls -lh bin/resnet50-HE bin/conv-HE bin/resnet50-OT 2>/dev/null

echo ""
echo "============ DONE ==========="
echo "OpenCheetah resnet50-SCI_HE: $(ls -lh /root/OpenCheetah-main/build/bin/resnet50-SCI_HE 2>/dev/null || echo MISSING)"
echo "HELiKs resnet50-HE:          $(ls -lh /root/heliks_probe/HELiKs/SCI/build_main/bin/resnet50-HE 2>/dev/null || echo MISSING)"
echo "HELiKs conv-HE:              $(ls -lh /root/heliks_probe/HELiKs/SCI/build_main/bin/conv-HE 2>/dev/null || echo MISSING)"
echo "HELiKs resnet50-OT:          $(ls -lh /root/heliks_probe/HELiKs/SCI/build_main/bin/resnet50-OT 2>/dev/null || echo MISSING)"
