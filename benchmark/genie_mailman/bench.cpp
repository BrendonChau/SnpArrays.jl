// Harness around GENIE's MatMult (mailman) on a PLINK .bed file.
// Build: GENIE=/path/to/GENIE (commit 19a97d4); g++ -O3 -DNDEBUG -std=c++14 -I$GENIE/include
//   bench.cpp $GENIE/src/{matmult,genotype,storage,functions}.cpp -o bench -pthread
//   bench gen  <prefix> <n> <m> <seed>
//   bench run  <prefix> <n> <m> <k> <threads> <reps> <seed>
#include "matmult.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
using namespace std;
// Globals that genotype.cpp declares extern; GENIE defines them in its drivers.
int verbose = 0; vector<vector<int>> jack_bin; vector<int> jack_block_size, snp_to_jackblock;
int Njack, jack_scheme, step_size, step_size_rem, jack_size; unsigned char mask2; int wordsize;
unsigned int unitsperword; int unitsize, nrow, ncol, Nsnp, Nindv; bool read_header; int global_snp_index;
vector<vector<bool>> annot_bool; int Nbin; bool use_mailman; vector<data> allgen; vector<genotype> allgen_mail;
vector<int> SNP_annot; unsigned char *gtype; std::mt19937 seedr;
struct timespec t0; void set_metadata() {}

static size_t bpc(int n) { return (n + 3) / 4; }

static void gen(const string& pre, int n, int m, unsigned seed) {
  mt19937_64 rng(seed); uniform_real_distribution<double> U(0.05, 0.5);
  ofstream bed(pre + ".bed", ios::binary); unsigned char mg[3] = {0x6c, 0x1b, 0x01}; bed.write((char*)mg, 3);
  vector<unsigned char> col(bpc(n));
  const unsigned char code[3] = {0x0, 0x2, 0x3};  // dosage of A2 -> PLINK code
  for (int k = 0; k < m; k++) {
    double p = U(rng); binomial_distribution<int> B(2, p); fill(col.begin(), col.end(), 0);
    for (int i = 0; i < n; i++) col[i / 4] |= code[B(rng)] << (2 * (i % 4));
    bed.write((char*)col.data(), col.size());
  }
  ofstream fam(pre + ".fam"); for (int i = 0; i < n; i++) fam << i << " " << i << " 0 0 0 -9\n";
  ofstream bim(pre + ".bim"); for (int k = 0; k < m; k++) bim << "1 s" << k << " 0 " << k + 1 << " A C\n";
}

static void fill_genotype(genotype& g, const string& pre, int n, int m) {
  g.Nsnp = m; g.Nindv = n;
  g.segment_size_hori = ceil(log(n) / log(3)); g.segment_size_ver = ceil(log(m) / log(3));
  g.Nsegments_hori = ceil(m * 1.0 / g.segment_size_hori); g.Nsegments_ver = ceil(n * 1.0 / g.segment_size_ver);
  g.p.assign(g.Nsegments_hori, vector<int>(n, 0)); g.columnsum.assign(m, 0);
  ifstream bed(pre + ".bed", ios::binary); bed.seekg(3); vector<unsigned char> col(bpc(n));
  const int dose[4] = {0, -1, 1, 2};
  for (int k = 0; k < m; k++) {
    bed.read((char*)col.data(), col.size()); int seg = k / g.segment_size_hori; int sum = 0;
    for (int i = 0; i < n; i++) { int d = dose[(col[i / 4] >> (2 * (i % 4))) & 3]; sum += d; g.p[seg][i] = 3 * g.p[seg][i] + d; }
    g.columnsum[k] = sum;
  }
  g.init_means(false);
}

static void write(const string& f, const MatrixXdr& M) { ofstream o(f, ios::binary); o.write((char*)M.data(), M.size() * sizeof(M(0, 0))); }

int main(int argc, char** argv) {
  string mode = argv[1], pre = argv[2]; int n = atoi(argv[3]), m = atoi(argv[4]);
  if (mode == "gen") { gen(pre, n, m, atoi(argv[5])); return 0; }
  int k = atoi(argv[5]), th = atoi(argv[6]), reps = atoi(argv[7]); unsigned seed = atoi(argv[8]);
  genotype g; fill_genotype(g, pre, n, m);
  mt19937_64 rng(seed); normal_distribution<double> N01;
  MatrixXdr Uin(n, k), Win(k, m);  // Uin: n x k probes; Win: k x m (GENIE takes op as k x p)
  for (int i = 0; i < Uin.size(); i++) Uin.data()[i] = N01(rng);
  for (int i = 0; i < Win.size(); i++) Win.data()[i] = N01(rng);
  MatrixXdr empty; MatMult mm(g, empty, false, true, false, false, true, th, k);
  MatrixXdr ZtU(m, k), WtZt(k, n);
  auto time = [&](auto f) { double best = 1e300; for (int r = 0; r < reps + 1; r++) {
      auto t0 = chrono::steady_clock::now(); f(); double s = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
      if (r > 0 || reps == 0) best = min(best, s); } return best; };
  double tpre = time([&] { mm.multiply_y_pre(Uin, k, ZtU, true); });
  double tpost = time([&] { mm.multiply_y_post(Win, k, WtZt, true); });
  printf("%d,%d,%d,%d,%.6f,%.6f\n", n, m, k, th, tpre, tpost);
  string tag = pre + "_k" + to_string(k);
  write(tag + "_U.f32", Uin); write(tag + "_W.f32", Win); write(tag + "_ZtU_genie.f32", ZtU); write(tag + "_ZW_genie.f32", WtZt);
}
