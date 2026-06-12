<script setup>
import { computed, onBeforeUnmount, ref } from 'vue'
import { batchStatus, csvUrl, imageUrl, startBatch } from '../api'
import StatusBadge from './StatusBadge.vue'

const props = defineProps({ config: { type: Object, required: true } })

const folder = ref('')
const outDir = ref('')
const threshold = ref(props.config.defaultThreshold)
const strict = ref(false)
const recursive = ref(true)
const sortMode = ref(props.config.sortModes[0])
const annScope = ref(props.config.annScopes[0])
const workers = ref(props.config.defaultWorkers)

const running = ref(false)
const progress = ref({ done: 0, total: 0, current: '' })
const error = ref('')
const result = ref(null)
const lightbox = ref('')
let timer = null

const percent = computed(() =>
  progress.value.total ? Math.round((progress.value.done / progress.value.total) * 100) : 0,
)

// 相册只展示有标注图的（确定/疑似闭眼），最多 200 张防卡顿
const galleryItems = computed(() =>
  result.value ? result.value.items.filter((it) => it.annotatedPath).slice(0, 200) : [],
)

async function run() {
  error.value = ''
  result.value = null
  running.value = true
  progress.value = { done: 0, total: 0, current: '' }
  try {
    const { taskId } = await startBatch({
      folder: folder.value,
      out_dir: outDir.value,
      threshold: threshold.value,
      strict: strict.value,
      recursive: recursive.value,
      sort_mode: sortMode.value,
      ann_scope: annScope.value,
      workers: workers.value,
    })
    timer = setInterval(async () => {
      try {
        const st = await batchStatus(taskId)
        progress.value = { done: st.done, total: st.total, current: st.current }
        if (st.state === 'done') {
          stopPolling()
          result.value = st.result
          running.value = false
        } else if (st.state === 'error') {
          stopPolling()
          error.value = st.error
          running.value = false
        }
      } catch (e) {
        stopPolling()
        error.value = e.message
        running.value = false
      }
    }, 800)
  } catch (e) {
    error.value = e.message
    running.value = false
  }
}

function stopPolling() {
  if (timer) {
    clearInterval(timer)
    timer = null
  }
}

onBeforeUnmount(stopPolling)
</script>

<template>
  <div>
    <div class="split">
      <div class="card">
        <h3>检测设置</h3>
        <div class="form-row">
          <label class="title">照片文件夹路径</label>
          <input v-model="folder" type="text" placeholder="例如 D:\photos\夏令营第一天" @keyup.enter="run" />
        </div>
        <div class="form-row">
          <label class="title">结果输出目录（可选）</label>
          <input v-model="outDir" type="text" placeholder="留空则在照片文件夹下建“筛查结果”" />
        </div>
        <div class="form-row">
          <label class="title">EAR 闭眼阈值：{{ threshold.toFixed(2) }}</label>
          <input v-model.number="threshold" type="range" min="0.10" max="0.30" step="0.01" />
        </div>
        <div class="form-row">
          <label class="title">原图分拣方式</label>
          <div class="radio-group">
            <label v-for="m in config.sortModes" :key="m">
              <input v-model="sortMode" type="radio" :value="m" /> {{ m }}
            </label>
          </div>
          <div class="hint">按结果放入 确定闭眼/疑似闭眼/正常/未检测到人脸 子文件夹；“移动”会改动原文件夹，请谨慎</div>
        </div>
        <div class="form-row">
          <label class="title">标注图</label>
          <div class="radio-group">
            <label v-for="m in config.annScopes" :key="m">
              <input v-model="annScope" type="radio" :value="m" /> {{ m }}
            </label>
          </div>
          <div class="hint">默认只给闭眼相关照片画框（复核时看谁闭眼），正常照片不画，更快</div>
        </div>
        <div class="form-row">
          <label class="title">并行进程数：{{ workers }}</label>
          <input v-model.number="workers" type="range" min="1" :max="config.maxWorkers" step="1" />
          <div class="hint">照片多时开多进程更快；每个进程启动有几秒加载开销</div>
        </div>
        <div class="form-row radio-group">
          <label class="check-label"><input v-model="recursive" type="checkbox" /> 包含子文件夹</label>
          <label class="check-label"><input v-model="strict" type="checkbox" /> 严格模式</label>
        </div>
        <button class="btn" :disabled="running" @click="run">
          {{ running ? '检测中…' : '开始批量检测' }}
        </button>
        <div v-if="error" class="error-box">{{ error }}</div>
        <div v-if="running" class="progress-wrap">
          <div class="progress-bar"><div class="fill" :style="{ width: percent + '%' }" /></div>
          <div class="progress-text">
            {{ progress.done }} / {{ progress.total || '…' }}　{{ progress.current }}
          </div>
        </div>
      </div>

      <div class="card">
        <h3>检测结果</h3>
        <template v-if="result">
          <div class="stat-grid">
            <div class="stat sure">
              <div class="num">{{ result.counts.sure }}</div>
              <div class="label">🔴 确定闭眼（直接排除）</div>
            </div>
            <div class="stat suspect">
              <div class="num">{{ result.counts.suspect }}</div>
              <div class="label">🟠 疑似闭眼（需复核）</div>
            </div>
            <div class="stat normal">
              <div class="num">{{ result.counts.normal }}</div>
              <div class="label">🟢 正常</div>
            </div>
            <div class="stat noface">
              <div class="num">{{ result.counts.noFace }}</div>
              <div class="label">⚪ 未检测到人脸</div>
            </div>
          </div>
          <div class="review-tip">
            共 {{ result.total }} 张，用时 {{ result.elapsed }} 秒 —— 你只需要人工看
            <b>{{ result.counts.suspect }}</b> 张（占
            {{ result.total ? Math.round((result.counts.suspect / result.total) * 100) : 0 }}%）。
          </div>
          <p>
            结果目录：<code>{{ result.outDir }}</code>
            　<a v-if="result.csvPath" class="btn ghost" style="padding: 5px 14px" :href="csvUrl(result.csvPath)">下载 CSV 报告</a>
          </p>
        </template>
        <p v-else-if="!running" style="color: var(--muted)">
          填好左侧文件夹路径，点击“开始批量检测”。跑完后这里显示统计、标注相册和明细表。
        </p>
      </div>
    </div>

    <div v-if="result && galleryItems.length" class="card">
      <h3>闭眼照片标注（确定闭眼在前，需复核的疑似在后，点击看大图）</h3>
      <div class="gallery">
        <div v-for="it in galleryItems" :key="it.path" class="item" @click="lightbox = imageUrl(it.annotatedPath)">
          <img :src="imageUrl(it.annotatedPath)" loading="lazy" :alt="it.name" />
          <div class="caption">
            <StatusBadge :status="it.status" />
            <span v-if="it.minEar"> EAR {{ it.minEar.toFixed(2) }}</span>
            <div class="name">{{ it.name }}</div>
          </div>
        </div>
      </div>
    </div>

    <div v-if="result" class="card">
      <h3>全部结果（{{ result.items.length }} 张）</h3>
      <div style="max-height: 480px; overflow: auto">
        <table class="result-table">
          <thead>
            <tr>
              <th>状态</th><th>文件名</th><th>人脸</th><th>闭眼</th><th>不确定</th><th>最低EAR</th><th>详情</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="it in result.items" :key="it.path">
              <td><StatusBadge :status="it.status" /></td>
              <td>{{ it.name }}</td>
              <td>{{ it.nFaces }}</td>
              <td>{{ it.nClosed }}</td>
              <td>{{ it.nUncertain }}</td>
              <td>{{ it.minEar ? it.minEar.toFixed(3) : '' }}</td>
              <td class="detail">{{ it.detail }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div v-if="lightbox" class="lightbox" @click="lightbox = ''">
      <img :src="lightbox" alt="大图" />
    </div>
  </div>
</template>
