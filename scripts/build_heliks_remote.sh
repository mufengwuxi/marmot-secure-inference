set -euo pipefail
LOG=/root/build_heliks.log
exec > >(tee "$LOG") 2>&1
cd /root/heliks_probe/HELiKs/SCI

apt-get install -y -qq libeigen3-dev >/tmp/apt_eigen.log 2>&1 || true
if [ ! -f src/CMakeLists.txt.bak_eigen ]; then cp src/CMakeLists.txt src/CMakeLists.txt.bak_eigen; fi
sed -i 's| NO_DEFAULT_PATH)||g' src/CMakeLists.txt

echo '=== rebuild SEAL v4.0.0 minimal deps ==='
rm -rf extern/SEAL/build build
cd extern/SEAL
mkdir -p build && cd build
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DSEAL_USE_INTEL_HEXL=OFF \
  -DSEAL_USE_ZLIB=OFF \
  -DSEAL_USE_ZSTD=OFF \
  -DSEAL_USE_MSGSL=OFF \
  -DSEAL_THROW_ON_TRANSPARENT_CIPHERTEXT=OFF \
  -DCMAKE_INSTALL_PREFIX=/root/heliks_probe/HELiKs/SCI/build \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
cmake --build . --parallel 8
cmake --install .

echo '=== build HELiKs SCI targets ==='
cd /root/heliks_probe/HELiKs/SCI
rm -rf build_main
mkdir -p build_main && cd build_main
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_NETWORKS=ON \
  -DBUILD_TESTS=ON \
  -DCMAKE_INSTALL_PREFIX=./install \
  -DEigen3_DIR=/usr/lib/cmake/eigen3 \
  -DSEAL_DIR=/root/heliks_probe/HELiKs/SCI/build/lib/cmake/SEAL-4.0
cmake --build . --target resnet50-HE conv-HE resnet50-OT --parallel 8
ls -lh bin/resnet50-HE bin/conv-HE bin/resnet50-OT
