const MODEL_DIR = new URL('./model/', window.location.href);

let modelData = null;

const $ = (id) => document.getElementById(id);

const fmt = (n, digits = 8) => Number(n).toFixed(digits);

const labelName = (v) => (Number(v) === 0 ? 'Bukan Hoaks' : 'Hoaks');

// ========================================
// 1. MEMUAT MODEL
// ========================================

async function loadModel() {
  $('model-status').textContent = 'Memulai pemuatan model...';
  $('model-status').classList.add('loading');

  $('submit-button').disabled = true;

  console.log('1. Memulai pemuatan model');

  try {
    const names = ['training-values.f32', 'training-indices.u16', 'training-indptr.u32', 'idf.f32', 'labels.u8', 'vocabulary.json'];

    const buffers = await Promise.all(
      names.map(async (name) => {
        console.log('Mengunduh:', name);

        const url = new URL(name, MODEL_DIR);

        const response = await fetch(url, {
          cache: 'no-store',
        });

        if (!response.ok) {
          throw new Error(`${name}: HTTP ${response.status}`);
        }

        let data;

        if (name.endsWith('.json')) {
          const content = await response.text();

          console.log('Ukuran vocabulary.json:', content.length, 'karakter');

          if (!content.trim()) {
            throw new Error('vocabulary.json kosong.');
          }

          try {
            data = JSON.parse(content);
          } catch (error) {
            throw new Error('vocabulary.json tidak valid atau terpotong.');
          }
        } else {
          data = await response.arrayBuffer();

          console.log(name, 'berhasil dibaca:', data.byteLength, 'byte');
        }

        console.log('Selesai membaca:', name);

        return data;
      }),
    );

    console.log('2. Semua file selesai diunduh');

    $('model-status').textContent = 'Mempersiapkan struktur data model...';

    modelData = {
      values: new Float32Array(buffers[0]),
      indices: new Uint16Array(buffers[1]),
      indptr: new Uint32Array(buffers[2]),
      idf: new Float32Array(buffers[3]),
      labels: new Uint8Array(buffers[4]),
      vocabulary: buffers[5],
    };

    console.log('3. Array model berhasil dibuat');

    if (!modelData.vocabulary || typeof modelData.vocabulary !== 'object' || Array.isArray(modelData.vocabulary)) {
      throw new Error('Struktur vocabulary.json tidak valid.');
    }

    if (Object.keys(modelData.vocabulary).length !== modelData.idf.length) {
      throw new Error('Jumlah vocabulary tidak sesuai dengan jumlah IDF.');
    }

    if (modelData.indptr.length !== modelData.labels.length + 1) {
      throw new Error('Jumlah indptr tidak sesuai dengan jumlah data latih.');
    }

    if (modelData.indices.length !== modelData.values.length) {
      throw new Error('Jumlah indices dan values berbeda.');
    }

    if (modelData.indptr[modelData.indptr.length - 1] !== modelData.values.length) {
      throw new Error('Struktur data training tidak sesuai.');
    }

    console.log('4. Pemeriksaan struktur model berhasil');

    modelData.featureNames = new Array(modelData.idf.length);

    for (const [word, index] of Object.entries(modelData.vocabulary)) {
      if (!Number.isInteger(index) || index < 0 || index >= modelData.idf.length) {
        throw new Error(`Indeks vocabulary tidak valid: ${word}`);
      }

      modelData.featureNames[index] = word;
    }

    console.log('5. Nama fitur berhasil dibuat');

    $('model-status').textContent = 'Model siap. ' + modelData.labels.length.toLocaleString('id-ID') + ' data latih berhasil dimuat.';

    $('model-status').classList.remove('loading');

    $('submit-button').disabled = false;

    console.log('6. MODEL BERHASIL DIMUAT');
  } catch (error) {
    console.error('KESALAHAN PEMUATAN MODEL:', error);

    $('model-status').textContent = 'Gagal memuat model: ' + error.message;

    $('model-status').classList.add('loading');
  }
}

// ========================================
// 2. TOKENISASI TEKS
// ========================================

function tokenize(text) {
  return text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || [];
}

// ========================================
// 3. TF-IDF
// ========================================

function makeQuery(text) {
  const tokens = tokenize(text);

  const counts = new Map();

  // Menghitung unigram dan bigram

  for (let i = 0; i < tokens.length; i++) {
    const terms = [tokens[i]];

    if (i > 0) {
      terms.push(tokens[i - 1] + ' ' + tokens[i]);
    }

    for (const term of terms) {
      const idx = modelData.vocabulary[term];

      if (idx !== undefined) {
        counts.set(idx, (counts.get(idx) || 0) + 1);
      }
    }
  }

  const entries = [];

  // TF x IDF

  for (const [idx, tf] of counts) {
    const idf = modelData.idf[idx];

    const tfidf = tf * idf;

    entries.push({
      index: idx,
      word: modelData.featureNames[idx],
      tf: tf,
      idf: idf,
      tfidf: tfidf,
      weight: 0,
    });
  }

  // Menghitung norma L2

  const norm = Math.sqrt(entries.reduce((sum, item) => sum + item.tfidf ** 2, 0));

  // Normalisasi bobot

  for (const item of entries) {
    item.weight = norm > 0 ? item.tfidf / norm : 0;
  }

  entries.sort((a, b) => a.index - b.index);

  return entries;
}

// ========================================
// 4. COSINE DISTANCE
// ========================================

function cosineDistance(query, row) {
  let a = 0;
  let b = 0;
  let dot = 0;

  while (a < query.length && b < row.end - row.start) {
    const qi = query[a].index;

    const ri = modelData.indices[row.start + b];

    if (qi === ri) {
      dot += query[a].weight * modelData.values[row.start + b];

      a++;
      b++;
    } else if (qi < ri) {
      a++;
    } else {
      b++;
    }
  }

  return Math.max(0, Math.min(2, 1 - dot));
}

// ========================================
// 5. RINCIAN COSINE DISTANCE
// ========================================

function explainDistance(query, index) {
  const start = modelData.indptr[index];

  const end = modelData.indptr[index + 1];

  let a = 0;
  let b = start;
  let similarity = 0;

  const contributions = [];

  while (a < query.length && b < end) {
    const qi = query[a].index;

    const ri = modelData.indices[b];

    if (qi === ri) {
      const qWeight = query[a].weight;

      const trainWeight = modelData.values[b];

      const product = qWeight * trainWeight;

      similarity += product;

      contributions.push({
        word: query[a].word,
        queryWeight: qWeight,
        trainWeight: trainWeight,
        product: product,
      });

      a++;
      b++;
    } else if (qi < ri) {
      a++;
    } else {
      b++;
    }
  }

  contributions.sort((a, b) => b.product - a.product);

  return {
    similarity: similarity,

    distance: Math.max(0, Math.min(2, 1 - similarity)),

    contributions: contributions,
  };
}

// ========================================
// 6. ALGORITMA KNN
// ========================================

function classify(text, k) {
  const query = makeQuery(text);

  const n = modelData.labels.length;

  const distances = new Array(n);

  // Menghitung jarak seluruh data latih

  for (let i = 0; i < n; i++) {
    const start = modelData.indptr[i];

    const end = modelData.indptr[i + 1];

    const distance = query.length ? cosineDistance(query, { start, end }) : 1;

    distances[i] = {
      index: i,
      distance: distance,
      label: modelData.labels[i],
    };
  }

  // Mengurutkan berdasarkan jarak terkecil

  distances.sort((a, b) => a.distance - b.distance || a.index - b.index);

  // Memilih K tetangga

  const neighbors = distances.slice(0, k);

  // Menghitung bobot voting

  const hasZero = neighbors.some((item) => item.distance === 0);

  neighbors.forEach((item) => {
    item.voteWeight = hasZero ? (item.distance === 0 ? 1 : 0) : 1 / item.distance;
  });

  const votes = [0, 0];

  const counts = [0, 0];

  neighbors.forEach((item) => {
    votes[item.label] += item.voteWeight;

    counts[item.label]++;
  });

  // Hasil kelas

  const winner = votes[1] > votes[0] ? 1 : 0;

  // Rincian Cosine setiap tetangga

  const explanations = neighbors.map((item) => {
    return {
      ...item,
      ...explainDistance(query, item.index),
    };
  });

  // Urutkan fitur TF-IDF terbesar

  const features = [...query].sort((a, b) => b.weight - a.weight);

  return {
    query,
    features,
    distances,
    neighbors,
    explanations,
    votes,
    counts,
    winner,
  };
}

// ========================================
// 7. TAMPILAN TF-IDF
// ========================================

function renderTFIDF(result) {
  $('tfidf-body').innerHTML =
    result.features
      .slice(0, 30)
      .map(
        (x, i) => `
          <tr>
            <td>${i + 1}</td>
            <td>${escapeHtml(x.word || '')}</td>
            <td>${x.tf}</td>
            <td>${fmt(x.idf, 6)}</td>
            <td>${fmt(x.tfidf, 8)}</td>
            <td>${fmt(x.weight, 8)}</td>
          </tr>
        `,
      )
      .join('') ||
    `<tr>
      <td colspan="6">
        Tidak ada kata yang cocok dengan kosakata model.
      </td>
    </tr>`;
}

// ========================================
// 8. TAMPILAN SELURUH JARAK
// ========================================

function renderDistances(result) {
  $('distance-body').innerHTML = result.distances
    .map(
      (x, i) => `
          <tr>
            <td>${i + 1}</td>
            <td>
              DL-${String(x.index + 1).padStart(5, '0')}
            </td>
            <td>${fmt(x.distance)}</td>
            <td>${labelName(x.label)}</td>
          </tr>
        `,
    )
    .join('');
}

// ========================================
// 9. TAMPILAN TETANGGA TERDEKAT
// ========================================

function renderNeighbors(result, k) {
  $('k-heading').textContent = k;

  $('neighbors-body').innerHTML = result.neighbors
    .map(
      (x, i) => `
          <tr>
            <td>${i + 1}</td>
            <td>
              DL-${String(x.index + 1).padStart(5, '0')}
            </td>
            <td>${fmt(x.distance)}</td>
            <td>${labelName(x.label)}</td>
          </tr>
        `,
    )
    .join('');
}

// ========================================
// 10. RINCIAN PERHITUNGAN COSINE
// ========================================

function renderDistanceExplanation(result) {
  $('neighbor-calculations').innerHTML = result.explanations
    .map((item, i) => {
      const rows = item.contributions
        .slice(0, 20)
        .map(
          (x, j) => `
              <tr>
                <td>${j + 1}</td>
                <td>${escapeHtml(x.word || '')}</td>
                <td>${fmt(x.queryWeight, 8)}</td>
                <td>${fmt(x.trainWeight, 8)}</td>
                <td>${fmt(x.product, 10)}</td>
              </tr>
            `,
        )
        .join('');

      return `
          <details class="calculation-detail">

            <summary>
              Tetangga ${i + 1} -
              DL-${String(item.index + 1).padStart(5, '0')}
              (${labelName(item.label)})
            </summary>

            <p>
              Cosine Similarity =
              ${fmt(item.similarity, 10)}
            </p>

            <p>
              Cosine Distance =
              1 - ${fmt(item.similarity, 10)}
              =
              <strong>${fmt(item.distance, 10)}</strong>
            </p>

            <p>
              Berikut adalah maksimal 20 kontribusi
              perkalian bobot fitur terbesar.
              Nilai similarity dihitung menggunakan
              seluruh fitur yang sama.
            </p>

            <div class="table-wrap">

              <table>

                <thead>
                  <tr>
                    <th>No</th>
                    <th>Kata / Fitur</th>
                    <th>Bobot Berita Uji</th>
                    <th>Bobot Data Latih</th>
                    <th>Hasil Perkalian</th>
                  </tr>
                </thead>

                <tbody>
                  ${
                    rows ||
                    `<tr>
                      <td colspan="5">
                        Tidak ditemukan fitur yang sama.
                      </td>
                    </tr>`
                  }
                </tbody>

              </table>

            </div>

          </details>
        `;
    })
    .join('');
}

// ========================================
// 11. RINCIAN VOTING
// ========================================

function renderVoting(result) {
  $('voting-body').innerHTML = [0, 1]
    .map(
      (c) => `
          <tr>
            <td>${labelName(c)}</td>
            <td>${result.counts[c]}</td>
            <td>${fmt(result.votes[c])}</td>
          </tr>
        `,
    )
    .join('');

  $('voting-detail-body').innerHTML = result.neighbors
    .map(
      (x, i) => `
          <tr>
            <td>${i + 1}</td>
            <td>
              DL-${String(x.index + 1).padStart(5, '0')}
            </td>
            <td>${labelName(x.label)}</td>
            <td>${fmt(x.distance)}</td>
            <td>${fmt(x.voteWeight)}</td>
          </tr>
        `,
    )
    .join('');

  $('final-voting').innerHTML = `
    <strong>Kesimpulan Perhitungan Voting</strong>

    <p>
      Total bobot Bukan Hoaks =
      ${fmt(result.votes[0])}
    </p>

    <p>
      Total bobot Hoaks =
      ${fmt(result.votes[1])}
    </p>

    <p>
      Bobot voting terbesar adalah kelas
      <strong>${labelName(result.winner)}</strong>.
    </p>

    <p>
      Hasil akhir klasifikasi:
      <strong>${labelName(result.winner)}</strong>.
    </p>
  `;
}

// ========================================
// 12. ESCAPE HTML
// ========================================

function escapeHtml(text) {
  return String(text).replace(
    /[&<>"']/g,
    (c) =>
      ({
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#39;',
      })[c],
  );
}

// ========================================
// 13. MENAMPILKAN HASIL
// ========================================

function render(result, k) {
  $('results').hidden = false;

  $('prediction').textContent = labelName(result.winner);

  $('prediction-detail').textContent = `Prediksi berdasarkan ${k} tetangga terdekat ` + `menggunakan distance-weighted voting.`;

  $('prediction-label').textContent = 'Label: ' + result.winner;

  renderTFIDF(result);

  renderDistances(result);

  renderNeighbors(result, k);

  renderDistanceExplanation(result);

  renderVoting(result);
}

// ========================================
// 14. FORM KLASIFIKASI
// ========================================

$('classify-form').addEventListener('submit', (event) => {
  event.preventDefault();

  $('error-message').textContent = '';

  const text = $('news-text').value.trim();

  const k = Number($('k-value').value);

  if (!text) {
    $('error-message').textContent = 'Masukkan teks berita terlebih dahulu.';

    return;
  }

  if (!modelData) {
    $('error-message').textContent = 'Model belum selesai dimuat.';

    return;
  }

  if (!modelData.vocabulary || modelData.indptr.length !== modelData.labels.length + 1) {
    $('error-message').textContent = 'Struktur data model tidak valid.';

    return;
  }

  if (!Number.isInteger(k) || k < 1 || k > modelData.labels.length) {
    $('error-message').textContent = 'Nilai K tidak valid.';

    return;
  }

  $('submit-button').disabled = true;

  $('submit-button').textContent = 'Menghitung...';

  setTimeout(() => {
    try {
      const result = classify(text, k);

      if (result.query.length === 0) {
        $('error-message').textContent = 'Tidak ada kata pada berita yang cocok ' + 'dengan kosakata model. Coba masukkan ' + 'teks berita yang lebih lengkap.';

        $('results').hidden = true;

        return;
      }

      render(result, k);
    } catch (error) {
      console.error(error);

      $('error-message').textContent = 'Perhitungan gagal: ' + error.message;
    } finally {
      $('submit-button').disabled = false;

      $('submit-button').textContent = 'Proses Klasifikasi';
    }
  }, 30);
});

// ========================================
// 15. MEMULAI APLIKASI
// ========================================

loadModel();
