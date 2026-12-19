#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG="geometric-robotics-lab"
VERSION="1.0.0"
ARCH="all"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

OUT_DIR="$ROOT/dist"
DEB_NAME="${PKG}_${VERSION}_${ARCH}.deb"
DEB_PATH="$OUT_DIR/$DEB_NAME"

mkdir -p "$OUT_DIR"
mkdir -p "$STAGE/DEBIAN"
mkdir -p "$STAGE/opt/$PKG"
mkdir -p "$STAGE/usr/bin"
mkdir -p "$STAGE/usr/share/applications"
mkdir -p "$STAGE/usr/share/icons/hicolor/scalable/apps"
mkdir -p "$STAGE/usr/share/doc/$PKG"

# Copy approved runtime files only (no .git, tests, caches, or dev artifacts)
cp -r "$ROOT/desktop_app" "$STAGE/opt/$PKG/"
cp -r "$ROOT/geomlab" "$STAGE/opt/$PKG/"
mkdir -p "$STAGE/opt/$PKG/results"
cp "$ROOT/results/"*.png "$ROOT/results/"*.json "$STAGE/opt/$PKG/results/"
find "$STAGE/opt/$PKG" -type d -name "__pycache__" -exec rm -rf {} +
find "$STAGE/opt/$PKG" -type f -name "*.pyc" -delete
find "$STAGE" -type d -exec chmod 0755 {} +
find "$STAGE/opt/$PKG" -type f -exec chmod 0644 {} +

# Launcher binary
cat > "$STAGE/usr/bin/$PKG" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/opt/geometric-robotics-lab${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m desktop_app.main "$@"
EOF
chmod 0755 "$STAGE/usr/bin/$PKG"

# Desktop entry, icon, docs
install -m 0644 "$ROOT/packaging/${PKG}.desktop" "$STAGE/usr/share/applications/${PKG}.desktop"
install -m 0644 "$ROOT/packaging/${PKG}.svg" "$STAGE/usr/share/icons/hicolor/scalable/apps/${PKG}.svg"
install -m 0644 "$ROOT/LICENSE" "$STAGE/usr/share/doc/${PKG}/copyright"
install -m 0644 "$ROOT/README.md" "$STAGE/usr/share/doc/${PKG}/README.md"

INSTALLED_KB="$(du -sk "$STAGE/opt" "$STAGE/usr" | awk '{s+=$1} END {print s}')"

cat > "$STAGE/DEBIAN/control" <<EOF
Package: ${PKG}
Version: ${VERSION}
Section: science
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_KB}
Depends: python3 (>= 3.10), python3-pyqt5, python3-numpy, python3-scipy, python3-matplotlib
Maintainer: Santapong <santapongsondhi@gmail.com>
Homepage: https://github.com/santapong/geometric-robotics-lab
Description: Native Qt5 desktop workbench for geometric robotics
 Interactive 3D desktop lab exploring Topology (SO(3) / 6D rotation continuity),
 Lie Groups & Algebras (SE(3) screw geodesics and PoE kinematics), Riemannian
 Manifolds (S^2 holonomy and SPD stiffness cones), and Tensors (Clebsch-Gordan
 equivariance and SO(3) Riemannian Flow Matching) for Embodied AI Robotics.
EOF
chmod 0644 "$STAGE/DEBIAN/control"

dpkg-deb --build --root-owner-group "$STAGE" "$DEB_PATH"
(cd "$OUT_DIR" && sha256sum "$DEB_NAME" > "${DEB_NAME}.sha256")
echo "Built: $DEB_PATH"
cat "${DEB_PATH}.sha256"
