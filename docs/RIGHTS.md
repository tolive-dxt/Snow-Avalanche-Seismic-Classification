# Rights and attribution

## Original materials

All rights reserved by the respective rights holders for the original code, model weights, aggregate results and documentation in this release. This deposit grants no additional license to reuse these materials. Contact the corresponding author regarding permissions. This notice does not limit rights provided by applicable law or by a separate third-party license.

## Third-party benchmark

The source in `third_party/simeon_benchmark/` retains the GNU General Public License version 3 supplied with the benchmark. The original [README](../third_party/simeon_benchmark/README.md), [license text](../third_party/simeon_benchmark/LICENSE.txt) and [description of changes](../third_party/simeon_benchmark/PACKAGING_CHANGES.md) accompany it. The benchmark's terms govern that component independently.

## Excluded materials

- Figure 1 contains map and photographic panels. Consult the journal article for this figure and its credits.
- The external `ComputeAttributesV2.py` implementation attributed to A. Maggi and C. Hibert and the `detect_peaks.py` dependency attributed to Marcos Duarte are excluded. Their redistribution terms could not be fully verified for the copies used here. Sample-level descriptors are excluded.
- To recompute descriptors from external waveforms, obtain authorized copies of the extractor and its dependencies. Make them importable in a separate Python environment. The required interface is `ComputeAttributesV2.calculate_all_attributes(data, 100, 0)`. The archived metric checks do not import these modules.
- The public release excludes raw seismic records, waveform segments, sample-level features, individual predictions and camera records. Access to restricted research data requires prior approval from the corresponding author.
