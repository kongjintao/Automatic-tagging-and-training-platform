<template>
  <AppShell>
    <div class="page-heading">
      <h1 class="page-title">数据集管理</h1>
      <el-button @click="router.push('/projects')">项目页</el-button>
      <el-button
        v-if="datasetTaskType !== 'classification'"
        type="primary"
        :disabled="!images.length"
        @click="router.push(`/datasets/${datasetId}/annotate`)"
      >
        进入标注工作台
      </el-button>
    </div>

    <div class="grid grid-3">
      <section class="card">
        <div class="muted">图片数</div>
        <h2>{{ summary.image_count ?? '-' }}</h2>
      </section>
      <section class="card">
        <div class="muted">标签数</div>
        <h2>{{ summary.label_count ?? '-' }}</h2>
      </section>
      <section class="card">
        <div class="muted">标注数</div>
        <h2>{{ summary.annotation_count ?? '-' }}</h2>
      </section>
    </div>

    <section class="card">
      <h3>图片与压缩包</h3>
      <div class="toolbar">
        <el-upload :auto-upload="false" :on-change="setImageFile" :show-file-list="false">
          <el-button>选择图片</el-button>
        </el-upload>
        <span class="muted">{{ imageFile?.name || '未选择图片' }}</span>
        <el-button type="primary" :disabled="!imageFile" @click="uploadImage">上传图片</el-button>
        <el-upload accept=".zip" :auto-upload="false" :on-change="setArchiveFile" :show-file-list="false">
          <el-button>选择数据集压缩包</el-button>
        </el-upload>
        <span class="muted">{{ archiveFile?.name || '未选择压缩包' }}</span>
        <el-button
          type="warning"
          :disabled="!archiveFile || archiveUploading"
          :loading="archiveUploading"
          @click="uploadArchive"
        >
          校验压缩包
        </el-button>
      </div>
      <el-alert
        v-if="archiveError"
        :title="archiveError"
        type="error"
        show-icon
        :closable="false"
        style="margin-bottom: 12px"
      />
      <el-alert
        v-if="archiveReport"
        :title="archiveReportTitle"
        type="success"
        show-icon
        :closable="false"
      />
      <el-collapse class="format-spec-collapse">
        <el-collapse-item title="压缩包格式要求" name="archive-format">
          <div class="format-spec">
            <section>
              <h4>通用要求</h4>
              <ul>
                <li>只支持 `.zip` 压缩包。</li>
                <li>压缩包根目录必须包含 `manifest.json` 或 `dataset.yaml`。</li>
                <li>图片格式支持 `.jpg`、`.jpeg`、`.png`、`.bmp`、`.tif`、`.tiff`。</li>
                <li>压缩包大小不能超过 2GB，文件数不能超过 50000。</li>
                <li>压缩包内路径不能是绝对路径，不能包含 `..`。</li>
              </ul>
            </section>
            <section>
              <h4>平台 JSON 格式</h4>
              <pre>{{ platformArchiveExample }}</pre>
            </section>
            <section>
              <h4>YOLO 格式</h4>
              <pre>{{ yoloArchiveExample }}</pre>
            </section>
            <section>
              <h4>当前说明</h4>
              <p class="muted">
                当前上传压缩包会先做结构校验并保存导入记录；如果要把压缩包内容自动写入图片、标签和标注，还需要继续实现导入落库步骤。
              </p>
            </section>
          </div>
        </el-collapse-item>
      </el-collapse>
    </section>

    <section class="card">
      <h3>自定义标签</h3>
      <div class="toolbar">
        <el-input v-model="labelForm.name" placeholder="标签名" style="width: 220px" />
        <el-color-picker v-model="labelForm.color" />
        <el-input-number v-model="labelForm.sort_order" :min="1" />
        <el-button type="primary" :disabled="!labelForm.name.trim()" @click="createLabel">添加标签</el-button>
      </div>
      <el-table :data="labels" style="width: 100%">
        <el-table-column label="序号" width="80">
          <template #default="{ $index }">
            {{ $index + 1 }}
          </template>
        </el-table-column>
        <el-table-column prop="name" label="标签名" />
        <el-table-column prop="color" label="颜色" width="120">
          <template #default="{ row }">
            <span class="color-chip" :style="{ background: row.color }" />
            {{ row.color }}
          </template>
        </el-table-column>
        <el-table-column label="操作" width="120">
          <template #default="{ row }">
            <el-button size="small" type="danger" @click="deleteLabel(row.id)">删除</el-button>
          </template>
        </el-table-column>
      </el-table>
    </section>

    <section class="card">
      <h3>数据集版本</h3>
      <div class="toolbar">
        <el-input v-model="versionForm.name" placeholder="版本名称" style="width: 220px" />
        <el-select v-model="versionForm.export_format" style="width: 220px">
          <el-option
            v-for="option in exportFormatOptions"
            :key="option.value"
            :label="option.label"
            :value="option.value"
          />
        </el-select>
        <div class="ratio-input-group">
          <span class="ratio-label">训练集比例</span>
          <el-input-number v-model="versionForm.train_ratio" :min="0" :max="1" :step="0.1" />
        </div>
        <div class="ratio-input-group">
          <span class="ratio-label">验证集比例</span>
          <el-input-number v-model="versionForm.val_ratio" :min="0" :max="1" :step="0.1" />
        </div>
        <div class="ratio-input-group">
          <span class="ratio-label">测试集比例</span>
          <el-input-number v-model="versionForm.test_ratio" :min="0" :max="1" :step="0.1" />
        </div>
        <span class="ratio-total-hint" :class="{ invalid: !ratioTotalValid }">
          比例合计：{{ ratioTotal.toFixed(2) }} / 1
        </span>
        <el-button
          type="primary"
          :loading="versionCreating"
          :disabled="versionCreating || !versionForm.name.trim() || !ratioTotalValid"
          @click="createVersion"
        >
          生成数据集版本
        </el-button>
      </div>
      <el-table :data="versions" style="width: 100%">
        <el-table-column label="序号" width="80">
          <template #default="{ $index }">
            {{ $index + 1 }}
          </template>
        </el-table-column>
        <el-table-column prop="name" label="版本" />
        <el-table-column prop="export_format" label="格式" width="120" />
        <el-table-column prop="class_count" label="实际类别" width="100" />
        <el-table-column label="类别映射" min-width="220" show-overflow-tooltip>
          <template #default="{ row }">
            {{ classMapText(row.class_map) }}
          </template>
        </el-table-column>
        <el-table-column prop="image_count" label="图片" width="100" />
        <el-table-column prop="annotation_count" label="标注" width="100" />
        <el-table-column label="操作" width="180">
          <template #default="{ row }">
            <el-button size="small" type="primary" @click="router.push(`/training/create?dataset_version_id=${row.id}`)">
              训练
            </el-button>
            <el-button size="small" type="danger" @click="deleteVersion(row)">
              删除
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </section>

    <section class="card table-card">
      <h3>图片列表</h3>
      <el-table :data="images" v-loading="imageLoading" style="width: 100%">
        <el-table-column label="序号" width="80">
          <template #default="{ $index }">
            {{ imageRowNumber($index) }}
          </template>
        </el-table-column>
        <el-table-column prop="filename" label="文件名" min-width="180" show-overflow-tooltip />
        <el-table-column prop="width" label="宽" width="100" />
        <el-table-column prop="height" label="高" width="100" />
        <el-table-column :label="imageStatusColumnLabel" width="140">
          <template #default="{ row }">
            {{ imageStatusText(row) }}
          </template>
        </el-table-column>
        <el-table-column v-if="isClassificationDataset" label="分类标签" min-width="180">
          <template #default="{ row }">
            <el-select
              v-model="row.classification_label_id"
              placeholder="选择类别"
              clearable
              @change="setClassificationLabel(row.id, row.classification_label_id)"
            >
              <el-option v-for="label in labels" :key="label.id" :label="label.name" :value="label.id" />
            </el-select>
          </template>
        </el-table-column>
        <el-table-column v-if="isSegmentationDataset" label="掩码类别" min-width="180">
          <template #default="{ row }">
            {{ maskLabelText(row) }}
          </template>
        </el-table-column>
        <el-table-column label="操作" width="220" fixed="right">
          <template #default="{ row }">
            <el-button
              v-if="isClassificationDataset || isSegmentationDataset"
              size="small"
              type="primary"
              @click="previewImage(row)"
            >
              {{ isSegmentationDataset ? (row.has_mask_preview ? '查看原图/掩码' : '查看原图') : '查看' }}
            </el-button>
            <el-button v-else size="small" type="primary" @click="router.push(`/datasets/${datasetId}/annotate`)">
              标注
            </el-button>
            <el-button
              size="small"
              type="danger"
              :loading="deletingImageIds.has(row.id)"
              @click="deleteImageRow(row)"
            >
              删除
            </el-button>
          </template>
        </el-table-column>
      </el-table>
      <div class="pagination-bar">
        <el-pagination
          v-model:current-page="imagePage"
          v-model:page-size="imagePageSize"
          :page-sizes="[50, 100, 200, 500]"
          :total="imageTotal"
          layout="total, sizes, prev, pager, next, jumper"
          @current-change="loadImages"
          @size-change="handleImagePageSizeChange"
        />
      </div>
    </section>

    <el-dialog v-model="previewDialogVisible" title="图片预览" width="720px" @closed="closePreviewImage">
      <div v-if="previewImageRow" class="image-preview-dialog">
        <div class="preview-stack">
          <img v-if="previewImageUrl" class="preview-image large-preview-image" :src="previewImageUrl" alt="dataset preview" />
          <img
            v-if="previewMaskUrl"
            class="preview-mask-image"
            :src="previewMaskUrl"
            :style="{ opacity: maskPreviewOpacity }"
            alt="mask preview"
          />
        </div>
        <div v-if="previewMaskUrl" class="mask-opacity-control">
          <span class="muted">掩码透明度</span>
          <el-slider v-model="maskPreviewOpacity" :min="0" :max="1" :step="0.05" style="width: 260px" />
        </div>
        <div class="preview-meta">
          <div><strong>文件名：</strong>{{ previewImageRow.filename }}</div>
          <div><strong>尺寸：</strong>{{ previewImageRow.width }} x {{ previewImageRow.height }}</div>
          <div v-if="isClassificationDataset">
            <strong>分类标签：</strong>{{ labelName(previewImageRow.classification_label_id) || '未分类' }}
          </div>
          <div v-if="isSegmentationDataset">
            <strong>掩码类别：</strong>{{ maskLabelText(previewImageRow) }}
          </div>
        </div>
      </div>
    </el-dialog>
  </AppShell>
</template>

<script setup lang="ts">
import { ElMessage, ElMessageBox, type UploadFile } from 'element-plus'
import { computed, onMounted, reactive, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'

import { http } from '../api/http'
import AppShell from '../components/AppShell.vue'
import { isHiddenDataset } from '../utils/datasets'

type LabelRow = {
  id: number
  name: string
  color: string
  sort_order: number
}

type DatasetVersionRow = {
  id: number
  name: string
  export_format: string
  image_count: number
  annotation_count: number
  class_count: number
  class_map?: {
    classes?: Array<{ class_id: number; label_name: string }>
  }
}

type ImageRow = {
  id: number
  filename: string
  width: number
  height: number
  status: string
  classification_label_id?: number | null
  mask_count?: number
  mask_label_ids?: number[]
  has_mask_file?: boolean
  has_mask_preview?: boolean
}

type PaginatedImagesResponse = {
  items: ImageRow[]
  total: number
  page: number
  page_size: number
}

const route = useRoute()
const router = useRouter()
const datasetId = Number(route.params.datasetId)
const imageFile = ref<File | null>(null)
const archiveFile = ref<File | null>(null)
const archiveUploading = ref(false)
const archiveError = ref('')
const versionCreating = ref(false)
const images = ref<ImageRow[]>([])
const imagePage = ref(1)
const imagePageSize = ref(100)
const imageTotal = ref(0)
const imageLoading = ref(false)
const deletingImageIds = ref(new Set<number>())
const previewDialogVisible = ref(false)
const previewImageRow = ref<ImageRow | null>(null)
const previewImageUrl = ref('')
const previewMaskUrl = ref('')
const maskPreviewOpacity = ref(0.55)
const labels = ref<LabelRow[]>([])
const versions = ref<DatasetVersionRow[]>([])
const summary = ref<Record<string, any>>({})
const archiveReport = ref<Record<string, any> | null>(null)
const platformArchiveExample = `dataset.zip
  manifest.json
  images/
    image_001.jpg
    image_002.png

manifest.json 示例:
{
  "labels": [
    { "name": "person", "color": "#00d9ff" }
  ],
  "images": [
    {
      "file": "images/image_001.jpg",
      "annotations": [
        {
          "label": "person",
          "type": "bbox",
          "geometry": { "x": 10, "y": 20, "width": 120, "height": 80 }
        }
      ]
    }
  ]
}`
const yoloArchiveExample = `dataset.zip
  dataset.yaml
  images/
    train/
    val/
  labels/
    train/
    val/

dataset.yaml 示例:
path: .
train: images/train
val: images/val
nc: 1
names:
  0: person`
const labelForm = reactive({ name: '', color: '#00d9ff', sort_order: 1 })
const versionForm = reactive({
  name: `version-${new Date().toISOString().slice(0, 10)}`,
  export_format: 'yolo',
  train_ratio: 0.8,
  val_ratio: 0.2,
  test_ratio: 0,
})
const ratioTotal = computed(() =>
  Number((versionForm.train_ratio + versionForm.val_ratio + versionForm.test_ratio).toFixed(4)),
)
const ratioTotalValid = computed(() => Math.abs(ratioTotal.value - 1) < 0.0001)
const datasetTaskType = computed(() => String(summary.value.task_type || 'detection'))
const isClassificationDataset = computed(() => datasetTaskType.value === 'classification')
const isSegmentationDataset = computed(() => datasetTaskType.value === 'segmentation')
const imageStatusColumnLabel = computed(() => {
  if (isClassificationDataset.value) return '分类状态'
  if (isSegmentationDataset.value) return '掩码状态'
  return '状态'
})
const archiveReportTitle = computed(() => {
  if (!archiveReport.value) return ''
  const sampleCount = archiveReport.value.sample_count
  const assetImageCount = archiveReport.value.asset_image_count ?? archiveReport.value.image_count
  const importSummary = archiveReport.value.import_summary
  const importedImages = importSummary?.imported_images
  const createdVersionId = importSummary?.created_dataset_version_id
  const parts = [`压缩包格式：${archiveReport.value.format}`]
  if (sampleCount != null) {
    parts.push(`样本数：${sampleCount}`)
    parts.push(`图片类文件：${assetImageCount}`)
  } else {
    parts.push(`图片数：${archiveReport.value.image_count}`)
  }
  if (importedImages != null) {
    parts.push(`已导入图片：${importedImages}`)
  }
  if (createdVersionId != null) {
    parts.push(`已生成版本：${createdVersionId}`)
  }
  return parts.join('，')
})
const exportFormatOptions = computed(() => {
  const options: Record<string, Array<{ label: string; value: string }>> = {
    detection: [{ label: 'YOLO26 目标检测', value: 'yolo' }],
    segmentation: [{ label: 'U-Net 语义分割掩码', value: 'unet_mask' }],
    instance_segmentation: [{ label: 'YOLO26 实例分割', value: 'yolo_seg' }],
    classification: [{ label: 'YOLO26 图像分类', value: 'yolo_classify' }],
    pose: [{ label: 'YOLO26 姿态估计', value: 'yolo_pose' }],
    obb: [{ label: 'YOLO26 旋转框检测', value: 'yolo_obb' }],
  }
  return options[datasetTaskType.value] ?? options.detection
})

watch(exportFormatOptions, (options) => {
  if (options.length && !options.some((option) => option.value === versionForm.export_format)) {
    versionForm.export_format = options[0].value
  }
})

function classMapText(classMap?: DatasetVersionRow['class_map']) {
  const classes = classMap?.classes ?? []
  if (!classes.length) return '未生成'
  return classes.map((item) => `${item.class_id}: ${item.label_name}`).join('，')
}

function setImageFile(file: UploadFile) {
  imageFile.value = file.raw ?? null
}

function setArchiveFile(file: UploadFile) {
  archiveFile.value = file.raw ?? null
  archiveReport.value = null
  archiveError.value = ''
}

const archiveErrorTranslations: Record<string, string> = {
  'Only .zip dataset archives are supported': '只支持 .zip 数据集压缩包。',
  'Dataset archive is too large': '数据集压缩包过大，不能超过 2GB。',
  'Dataset archive contains too many files': '数据集压缩包内文件数量过多，不能超过 50000 个。',
  'Archive root must contain manifest.json or dataset.yaml':
    '压缩包根目录必须包含 manifest.json 或 dataset.yaml。',
  'Archive contains no supported image files': '压缩包内没有支持的图片文件。',
}

function getErrorMessage(error: unknown) {
  const response = (error as { response?: { data?: { detail?: unknown } } }).response
  const detail = response?.data?.detail
  const rawMessage = typeof detail === 'string' ? detail : (error as { message?: string }).message || '请求失败'
  return archiveErrorTranslations[rawMessage] ?? rawMessage
}

function imageRowNumber(index: number) {
  return (imagePage.value - 1) * imagePageSize.value + index + 1
}

function imageStatusText(row: ImageRow) {
  if (isClassificationDataset.value) {
    return row.classification_label_id ? '已分类' : '未分类'
  }
  if (isSegmentationDataset.value) {
    if (row.has_mask_file) return '已有掩码'
    return row.has_mask_preview ? '已有分割标注' : '缺少掩码'
  }
  return row.status
}

function labelName(labelId?: number | null) {
  return labels.value.find((label) => label.id === labelId)?.name || ''
}

function maskLabelText(row: ImageRow) {
  const labelIds = row.mask_label_ids ?? []
  if (!labelIds.length) return '无掩码'
  return labelIds.map((labelId) => labelName(labelId) || `标签 ${labelId}`).join('，')
}

function setImageDeleting(imageId: number, isDeleting: boolean) {
  const next = new Set(deletingImageIds.value)
  if (isDeleting) {
    next.add(imageId)
  } else {
    next.delete(imageId)
  }
  deletingImageIds.value = next
}

async function loadMetadata() {
  const [summaryRes, labelsRes, versionsRes] = await Promise.all([
    http.get(`/datasets/${datasetId}/summary`),
    http.get(`/datasets/${datasetId}/labels`),
    http.get(`/datasets/${datasetId}/versions`),
  ])
  summary.value = summaryRes.data
  if (isHiddenDataset(summaryRes.data)) {
    ElMessage.info('该演示数据集已隐藏，不在当前页面展示。')
    await router.replace('/projects')
    return
  }
  labels.value = labelsRes.data
  versions.value = versionsRes.data
}

async function loadImages(page = imagePage.value) {
  imageLoading.value = true
  try {
    const { data } = await http.get<PaginatedImagesResponse>(`/datasets/${datasetId}/images`, {
      params: { page, page_size: imagePageSize.value },
    })
    images.value = data.items
    imageTotal.value = data.total
    imagePage.value = data.page
    imagePageSize.value = data.page_size
  } finally {
    imageLoading.value = false
  }
}

async function load() {
  await Promise.all([loadMetadata(), loadImages()])
}

function handleImagePageSizeChange() {
  imagePage.value = 1
  void loadImages(1)
}

async function refreshImagesAfterDelete() {
  const nextTotal = Math.max(0, imageTotal.value - 1)
  const maxPage = Math.max(1, Math.ceil(nextTotal / imagePageSize.value))
  const nextPage = Math.min(imagePage.value, maxPage)
  await Promise.all([loadMetadata(), loadImages(nextPage)])
}

async function uploadImage() {
  if (!imageFile.value) return
  const form = new FormData()
  form.append('image', imageFile.value)
  await http.post(`/datasets/${datasetId}/images`, form)
  imageFile.value = null
  await Promise.all([loadMetadata(), loadImages(imagePage.value)])
}

async function uploadArchive() {
  if (!archiveFile.value) return
  const form = new FormData()
  form.append('archive', archiveFile.value)
  archiveUploading.value = true
  archiveError.value = ''
  archiveReport.value = null
  try {
    const { data } = await http.post(`/datasets/${datasetId}/import-archive`, form, { timeout: 600000 })
    archiveReport.value = data.report
    archiveFile.value = null
    imagePage.value = 1
    await load()
    const importedImages = data.import_summary?.imported_images
    ElMessage.success(
      importedImages != null
        ? `压缩包校验并导入通过，已导入图片：${importedImages}`
        : `压缩包校验通过，样本数：${data.report.sample_count ?? data.report.image_count}`,
    )
  } catch (error) {
    archiveError.value = `压缩包校验失败：${getErrorMessage(error)}`
    ElMessage.error(archiveError.value)
  } finally {
    archiveUploading.value = false
  }
}

async function createLabel() {
  await http.post(`/datasets/${datasetId}/labels`, {
    ...labelForm,
    sort_order: Math.max(0, labelForm.sort_order - 1),
  })
  labelForm.name = ''
  labelForm.sort_order = 1
  await load()
}

async function deleteLabel(labelId: number) {
  await http.delete(`/labels/${labelId}`)
  await load()
}

async function setClassificationLabel(imageId: number, labelId?: number | null) {
  await http.put(`/images/${imageId}/classification-label`, { label_id: labelId ?? null })
  await loadMetadata()
}

function closePreviewImage() {
  if (previewImageUrl.value) {
    URL.revokeObjectURL(previewImageUrl.value)
  }
  if (previewMaskUrl.value) {
    URL.revokeObjectURL(previewMaskUrl.value)
  }
  previewImageUrl.value = ''
  previewMaskUrl.value = ''
  previewImageRow.value = null
}

async function previewImage(row: ImageRow) {
  closePreviewImage()
  previewImageRow.value = row
  previewDialogVisible.value = true
  try {
    const { data } = await http.get(`/images/${row.id}/file`, { responseType: 'blob' })
    previewImageUrl.value = URL.createObjectURL(data)
    if (isSegmentationDataset.value && row.has_mask_preview) {
      const maskRes = await http.get(`/images/${row.id}/mask`, { responseType: 'blob' })
      previewMaskUrl.value = URL.createObjectURL(maskRes.data)
    }
  } catch (error) {
    ElMessage.error(`加载图片失败：${getErrorMessage(error)}`)
  }
}

async function deleteImageRow(row: ImageRow) {
  try {
    await ElMessageBox.confirm(`确定删除图片“${row.filename}”吗？该图片的标注也会一起删除。`, '删除图片', {
      confirmButtonText: '删除',
      cancelButtonText: '取消',
      type: 'warning',
      confirmButtonClass: 'el-button--danger',
    })
  } catch {
    return
  }

  setImageDeleting(row.id, true)
  try {
    await http.delete(`/images/${row.id}`)
    if (previewImageRow.value?.id === row.id) {
      previewDialogVisible.value = false
      closePreviewImage()
    }
    ElMessage.success('图片已删除')
    await refreshImagesAfterDelete()
  } catch (error) {
    ElMessage.error(`删除图片失败：${getErrorMessage(error)}`)
  } finally {
    setImageDeleting(row.id, false)
  }
}

async function deleteVersion(row: DatasetVersionRow) {
  try {
    await ElMessageBox.confirm(
      `确定删除数据集版本“${row.name}”吗？导出的数据集目录也会一起删除。`,
      '删除数据集版本',
      {
        confirmButtonText: '删除',
        cancelButtonText: '取消',
        type: 'warning',
      },
    )
  } catch {
    return
  }

  try {
    await http.delete(`/dataset-versions/${row.id}`)
    ElMessage.success('数据集版本已删除')
    await loadMetadata()
  } catch (error) {
    ElMessage.error(`删除数据集版本失败：${getErrorMessage(error)}`)
  }
}

async function createVersion() {
  if (!ratioTotalValid.value) {
    ElMessage.error('训练集、验证集、测试集比例合计必须为 1')
    return
  }
  versionCreating.value = true
  try {
    const { data } = await http.post(`/datasets/${datasetId}/versions`, versionForm, { timeout: 600000 })
    await loadMetadata()
    ElMessage.success(
      `数据集版本已生成：${data.name}，图片 ${data.image_count}，类别 ${data.class_count}`,
    )
  } catch (error) {
    ElMessage.error(`生成数据集版本失败：${getErrorMessage(error)}`)
  } finally {
    versionCreating.value = false
  }
}

onMounted(load)
</script>
