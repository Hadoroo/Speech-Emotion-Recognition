a0a:MFCC only, MFCC → 1D-CNN
a0b:MFMC only, MFMC → 1D-CNN
a0c:Early fusion, MFCC + MFMC digabung sebelum CNN
a0d:Two-branch fusion, Cabang CNN terpisah, lalu fusion sederhana
a1:GWO + baseline combined features, GWO untuk seleksi fitur pada fitur gabungan
a2:Two-branch + attention fusion, Cabang terpisah dengan attention saat fusion
a3: GWO + two-branch + attention, Seleksi fitur GWO dan attention fusion