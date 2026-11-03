// A GPU build's model lives outside the installer; see scripts/build_gpu.py.
const { build } = require('../package.json');

module.exports = {
  ...build,
  extraResources: build.extraResources.filter((resource) => resource.to !== 'models'),
};
