<template>
  <AppShell>
    <div class="page-heading">
      <h1 class="page-title">标注工作台</h1>
      <div class="toolbar compact-toolbar">
        <el-button @click="router.push('/projects')">项目页</el-button>
        <el-button @click="router.push(`/datasets/${datasetId}`)">数据集管理</el-button>
        <el-button :type="tool === 'select' ? 'primary' : 'default'" @click="setTool('select')">选择 V</el-button>
        <el-button :type="tool === 'bbox' ? 'primary' : 'default'" @click="setTool('bbox')">矩形框 R</el-button>
        <el-button :type="tool === 'polygon' ? 'primary' : 'default'" @click="setTool('polygon')">多边形 P</el-button>
        <el-button v-if="isPoseDataset" :type="tool === 'keypoint' ? 'primary' : 'default'" @click="setTool('keypoint')">
          关键点 K
        </el-button>
        <el-button v-if="tool === 'polygon'" :disabled="!canFinishPolygon" @click="finishDraftPolygon">
          完成多边形
        </el-button>
        <el-button v-if="tool === 'polygon'" :disabled="!draftPolygon.length" @click="cancelDraftPolygon">
          取消多边形
        </el-button>
        <el-button :disabled="!canUndo" @click="undo">撤销</el-button>
        <el-button :disabled="!canRedo" @click="redo">重做</el-button>
        <el-button type="danger" :disabled="!canDeleteSelected" @click="deleteSelected">
          删除
        </el-button>
        <el-button type="primary" :disabled="!selectedImageId" @click="saveAnnotations">保存标注</el-button>
      </div>
    </div>

    <div class="workspace annotation-workspace">
      <section class="card annotation-side" v-loading="imageLoading">
        <h3>图片列表</h3>
        <el-scrollbar height="640px">
          <button
            v-for="image in images"
            :key="image.id"
            class="image-list-item"
            :class="{ active: image.id === selectedImageId }"
            @click="selectImage(image.id)"
          >
            <span class="status-dot" :class="image.status" />
            <span class="image-name">{{ image.filename }}</span>
            <span class="muted">{{ image.width }} x {{ image.height }}</span>
          </button>
        </el-scrollbar>
        <div class="side-pagination">
          <el-pagination
            v-model:current-page="imagePage"
            v-model:page-size="imagePageSize"
            small
            :page-sizes="[50, 100, 200, 500]"
            :total="imageTotal"
            layout="total, sizes, prev, pager, next, jumper"
            @current-change="handleImagePageChange"
            @size-change="handleImagePageSizeChange"
          />
        </div>
      </section>

      <section class="annotation-canvas-panel">
        <div class="canvas-toolbar">
          <span class="muted">当前工具：{{ currentToolLabel }}</span>
          <div class="toolbar compact-toolbar">
            <span class="muted">缩放 {{ zoomPercent }}%</span>
            <el-button size="small" @click="zoomOut">-</el-button>
            <el-button size="small" @click="resetZoom">100%</el-button>
            <el-button size="small" @click="zoomIn">+</el-button>
          </div>
          <div v-if="maskUrl" class="toolbar compact-toolbar mask-toolbar">
            <span class="muted">掩码透明度</span>
            <el-slider v-model="maskOpacity" :min="0" :max="1" :step="0.05" style="width: 160px" />
          </div>
          <span class="muted">
            快捷键：V 选择，R 画框，P 多边形{{ isPoseDataset ? '，K 关键点' : '' }}，Enter 完成多边形，Esc 取消，Delete 删除，Ctrl+Z 撤销，Ctrl+Y 重做，滚轮缩放
          </span>
        </div>

        <div class="annotation-stage-shell" @wheel.prevent="onWheelZoom">
          <div v-if="selectedImageId" class="annotation-stage" :style="{ transform: `scale(${zoom})` }">
            <img
              ref="imageElement"
              class="annotation-image"
              :src="imageUrl"
              alt="selected dataset item"
              @load="onImageLoaded"
              draggable="false"
            />
            <img
              v-if="maskUrl"
              class="mask-overlay-image"
              :src="maskUrl"
              :style="{ opacity: maskOpacity }"
              alt="mask overlay"
              draggable="false"
            />
            <svg
              ref="svgElement"
              class="annotation-svg"
              :viewBox="`0 0 ${imageSize.width} ${imageSize.height}`"
              @pointerdown="onCanvasPointerDown"
              @pointermove="onCanvasPointerMove"
              @pointerup="finishPointerAction"
              @pointerleave="finishPointerAction"
            >
              <g v-for="(annotation, index) in annotations" :key="index">
                <template v-if="isBboxAnnotation(annotation)">
                  <rect
                    class="annotation-rect"
                    :class="{ selected: index === selectedAnnotationIndex }"
                    :x="annotation.geometry_json.x"
                    :y="annotation.geometry_json.y"
                    :width="annotation.geometry_json.width"
                    :height="annotation.geometry_json.height"
                    :stroke="labelColor(annotation.label_id)"
                    @pointerdown.stop="startMove(index, $event)"
                  />
                  <text
                    class="annotation-label"
                    :x="annotation.geometry_json.x"
                    :y="Math.max(14, annotation.geometry_json.y - 6)"
                    :fill="labelColor(annotation.label_id)"
                  >
                    {{ labelName(annotation.label_id) }}
                  </text>
                  <g v-if="annotation.geometry_json.keypoints?.length">
                    <line
                      v-for="segment in keypointSegments(annotation)"
                      :key="segment.key"
                      class="keypoint-link"
                      :x1="segment.x1"
                      :y1="segment.y1"
                      :x2="segment.x2"
                      :y2="segment.y2"
                      :stroke="labelColor(annotation.label_id)"
                    />
                    <g
                      v-for="keypoint in visibleKeypoints(annotation)"
                      :key="keypoint.index"
                      class="keypoint-node"
                      :class="{
                        selected: index === selectedAnnotationIndex && keypoint.index === selectedKeypointIndex,
                        occluded: keypoint.visible === 1,
                      }"
                      @pointerdown.stop="startKeypointMove(index, keypoint.index, $event)"
                    >
                      <circle
                        :cx="keypoint.x"
                        :cy="keypoint.y"
                        r="5"
                        :stroke="labelColor(annotation.label_id)"
                      />
                      <text :x="keypoint.x + 7" :y="keypoint.y - 7">
                        {{ keypoint.index + 1 }}
                      </text>
                    </g>
                  </g>
                  <template v-if="index === selectedAnnotationIndex">
                    <circle
                      v-for="handle in resizeHandles(annotation)"
                      :key="handle.name"
                      class="resize-handle"
                      :cx="handle.x"
                      :cy="handle.y"
                      r="6"
                      @pointerdown.stop="startResize(index, handle.name, $event)"
                    />
                  </template>
                </template>
                <template v-else-if="isPolygonAnnotation(annotation)">
                  <polygon
                    class="annotation-polygon"
                    :class="{ selected: index === selectedAnnotationIndex }"
                    :points="polygonPointsAttr(annotation.geometry_json.points)"
                    :fill="labelColor(annotation.label_id)"
                    :stroke="labelColor(annotation.label_id)"
                    @pointerdown="selectPolygon(index, $event)"
                  />
                  <text
                    v-if="annotation.geometry_json.points.length"
                    class="annotation-label"
                    :x="annotation.geometry_json.points[0].x"
                    :y="Math.max(14, annotation.geometry_json.points[0].y - 6)"
                    :fill="labelColor(annotation.label_id)"
                  >
                    {{ labelName(annotation.label_id) }}
                  </text>
                  <circle
                    v-for="(point, pointIndex) in annotation.geometry_json.points"
                    :key="pointIndex"
                    class="polygon-point"
                    :class="{ selected: index === selectedAnnotationIndex }"
                    :cx="point.x"
                    :cy="point.y"
                    r="4"
                  />
                </template>
              </g>
              <polyline
                v-if="draftPolygon.length"
                class="annotation-polygon draft"
                :points="polygonPointsAttr(draftPolygon)"
              />
              <circle
                v-for="(point, pointIndex) in draftPolygon"
                :key="`draft-${pointIndex}`"
                class="polygon-point draft"
                :cx="point.x"
                :cy="point.y"
                r="5"
              />
              <rect
                v-if="draftRect"
                class="annotation-rect draft"
                :x="draftRect.x"
                :y="draftRect.y"
                :width="draftRect.width"
                :height="draftRect.height"
              />
            </svg>
          </div>
          <span v-else class="muted">请选择左侧图片</span>
        </div>
      </section>

      <section class="card annotation-panel">
        <h3>标注属性</h3>
        <el-form label-position="top">
          <el-form-item label="标签">
            <el-select v-model="bboxForm.label_id" placeholder="选择标签" style="width: 100%" @change="applyFormToSelected">
              <el-option v-for="label in labels" :key="label.id" :label="label.name" :value="label.id" />
            </el-select>
          </el-form-item>

          <div class="coord-grid">
            <el-form-item label="X">
              <el-input-number v-model="bboxForm.x" :min="0" :precision="0" controls-position="right" />
            </el-form-item>
            <el-form-item label="Y">
              <el-input-number v-model="bboxForm.y" :min="0" :precision="0" controls-position="right" />
            </el-form-item>
            <el-form-item label="宽">
              <el-input-number v-model="bboxForm.width" :min="1" :precision="0" controls-position="right" />
            </el-form-item>
            <el-form-item label="高">
              <el-input-number v-model="bboxForm.height" :min="1" :precision="0" controls-position="right" />
            </el-form-item>
          </div>

          <div class="toolbar">
            <el-button :disabled="!canEditSelectedBox" @click="applyFormToSelected">
              应用到选中框
            </el-button>
            <el-button :disabled="!canAddBox" @click="addBoxFromForm">按坐标添加</el-button>
          </div>
        </el-form>

        <template v-if="isPoseDataset">
          <h3>关键点</h3>
          <div class="toolbar compact-toolbar">
            <el-button size="small" :disabled="!canEditKeypoints" @click="previousKeypoint">上一点</el-button>
            <el-button size="small" :disabled="!canEditKeypoints" @click="nextKeypoint">下一点</el-button>
            <el-button size="small" :disabled="!canEditKeypoints" @click="markActiveKeypoint(2)">可见</el-button>
            <el-button size="small" :disabled="!canEditKeypoints" @click="markActiveKeypoint(1)">遮挡</el-button>
            <el-button size="small" :disabled="!canEditKeypoints" @click="markActiveKeypoint(0)">未标注</el-button>
          </div>
          <el-table
            :data="keypointRows"
            height="260"
            style="width: 100%; margin-top: 12px"
            :row-class-name="keypointRowClass"
            @row-click="selectKeypointRow"
          >
            <el-table-column prop="displayIndex" label="#" width="52" />
            <el-table-column prop="name" label="名称" min-width="110" />
            <el-table-column prop="status" label="状态" width="82" />
          </el-table>
        </template>

        <h3>标注列表</h3>
        <el-table :data="annotations" height="300" style="width: 100%" @row-click="selectAnnotationByRow">
          <el-table-column label="对象" min-width="110">
            <template #default="{ row, $index }">
              <span class="color-chip" :style="{ background: labelColor(row.label_id) }" />
              {{ labelName(row.label_id) || `对象 ${$index + 1}` }}
            </template>
          </el-table-column>
          <el-table-column label="坐标" min-width="150">
            <template #default="{ row }">
              {{ annotationCoordinateText(row) }}
            </template>
          </el-table-column>
          <el-table-column label="操作" width="90">
            <template #default="{ row }">
              <el-button size="small" type="danger" :disabled="row.type === 'mask'" @click.stop="deleteAnnotation(row)">
                删除
              </el-button>
            </template>
          </el-table-column>
        </el-table>
      </section>
    </div>
  </AppShell>
</template>

<script setup lang="ts">
import { ElMessage } from 'element-plus'
import { computed, nextTick, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'

import { http } from '../api/http'
import AppShell from '../components/AppShell.vue'
import { isHiddenDataset } from '../utils/datasets'

type Tool = 'select' | 'bbox' | 'polygon' | 'keypoint'
type PointerAction = 'drawing' | 'moving' | 'resizing' | 'moving-keypoint' | null
type ResizeHandle = 'nw' | 'ne' | 'sw' | 'se'

type ImageRow = {
  id: number
  filename: string
  width: number
  height: number
  status: string
  mask_count?: number
  mask_label_ids?: number[]
}

type PaginatedImagesResponse = {
  items: ImageRow[]
  total: number
  page: number
  page_size: number
}

type LabelRow = {
  id: number
  name: string
  color?: string
}

type Keypoint = {
  name: string
  x: number
  y: number
  visible: number
}

type Point = {
  x: number
  y: number
}

type AnnotationType = 'bbox' | 'polygon' | 'mask'

type BboxGeometry = {
  type: 'bbox'
  x: number
  y: number
  width: number
  height: number
  keypoints?: Keypoint[]
}

type PolygonGeometry = {
  type: 'polygon'
  points?: Point[]
}

type MaskGeometry = {
  type: 'mask'
  mask_path?: string
  split?: string
}

type Geometry = BboxGeometry | PolygonGeometry | MaskGeometry

type AnnotationRow = {
  id?: number
  label_id: number
  type: AnnotationType
  geometry_json: Geometry
}

type BboxAnnotationRow = AnnotationRow & {
  type: 'bbox'
  geometry_json: BboxGeometry
}

type PolygonAnnotationRow = AnnotationRow & {
  type: 'polygon'
  geometry_json: PolygonGeometry & { points: Point[] }
}

const MIN_BOX_SIZE = 4
const COCO_KEYPOINT_NAMES = [
  'nose',
  'left_eye',
  'right_eye',
  'left_ear',
  'right_ear',
  'left_shoulder',
  'right_shoulder',
  'left_elbow',
  'right_elbow',
  'left_wrist',
  'right_wrist',
  'left_hip',
  'right_hip',
  'left_knee',
  'right_knee',
  'left_ankle',
  'right_ankle',
]
const COCO_SKELETON = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
]
const DEFAULT_LABELS = [
  { name: '目标 A', color: '#00d9ff' },
  { name: '目标 B', color: '#00d084' },
  { name: '目标 C', color: '#ffb020' },
  { name: '背景', color: '#8f98a8' },
  { name: '其他', color: '#ff6b35' },
]

const route = useRoute()
const router = useRouter()
const datasetId = Number(route.params.datasetId)
const images = ref<ImageRow[]>([])
const imagePage = ref(1)
const imagePageSize = ref(100)
const imageTotal = ref(0)
const imageLoading = ref(false)
const labels = ref<LabelRow[]>([])
const summary = ref<Record<string, any>>({})
const selectedImageId = ref<number>()
const selectedAnnotationIndex = ref<number>()
const selectedKeypointIndex = ref(0)
const imageUrl = ref('')
const maskUrl = ref('')
const maskOpacity = ref(0.5)
const annotations = ref<AnnotationRow[]>([])
const undoStack = ref<AnnotationRow[][]>([])
const redoStack = ref<AnnotationRow[][]>([])
const imageElement = ref<HTMLImageElement>()
const svgElement = ref<SVGSVGElement>()
const tool = ref<Tool>('bbox')
const zoom = ref(1)
const pointerAction = ref<PointerAction>(null)
const actionStart = ref<Point | null>(null)
const actionSnapshot = ref<BboxAnnotationRow | null>(null)
const resizeHandle = ref<ResizeHandle | null>(null)
const draftRect = ref<BboxGeometry | null>(null)
const draftPolygon = ref<Point[]>([])
const imageSize = reactive({ width: 1, height: 1 })
const bboxForm = reactive({
  label_id: undefined as number | undefined,
  x: 0,
  y: 0,
  width: 100,
  height: 100,
})

const canAddBox = computed(() => Boolean(selectedImageId.value && bboxForm.label_id))
const canUndo = computed(() => undoStack.value.length > 0)
const canRedo = computed(() => redoStack.value.length > 0)
const zoomPercent = computed(() => Math.round(zoom.value * 100))
const isClassificationDataset = computed(() => summary.value.task_type === 'classification')
const isPoseDataset = computed(() => summary.value.task_type === 'pose')
const isSegmentationDataset = computed(() => summary.value.task_type === 'segmentation')
const selectedAnnotation = computed(() =>
  selectedAnnotationIndex.value === undefined ? undefined : annotations.value[selectedAnnotationIndex.value],
)
const canEditSelectedBox = computed(() => isBboxAnnotation(selectedAnnotation.value))
const canDeleteSelected = computed(() => Boolean(selectedAnnotation.value && selectedAnnotation.value.type !== 'mask'))
const canEditKeypoints = computed(() => Boolean(isPoseDataset.value && canEditSelectedBox.value))
const canFinishPolygon = computed(() => Boolean(bboxForm.label_id && draftPolygon.value.length >= 3))
const currentToolLabel = computed(() => {
  if (tool.value === 'bbox') return '矩形框'
  if (tool.value === 'polygon') return '多边形'
  if (tool.value === 'keypoint') return '关键点'
  return '选择'
})
const keypointRows = computed(() => {
  const keypoints = isBboxAnnotation(selectedAnnotation.value) ? selectedAnnotation.value.geometry_json.keypoints ?? [] : []
  return keypoints.map((keypoint, index) => ({
    ...keypoint,
    index,
    displayIndex: index + 1,
    status: keypoint.visible === 2 ? '可见' : keypoint.visible === 1 ? '遮挡' : '未标注',
  }))
})

function isBboxAnnotation(annotation: AnnotationRow | undefined): annotation is BboxAnnotationRow {
  const geometry = annotation?.geometry_json
  return Boolean(
    annotation?.type === 'bbox' &&
      geometry?.type === 'bbox' &&
      typeof geometry.x === 'number' &&
      typeof geometry.y === 'number' &&
      typeof geometry.width === 'number' &&
      typeof geometry.height === 'number',
  )
}

function isPolygonAnnotation(annotation: AnnotationRow | undefined): annotation is PolygonAnnotationRow {
  const geometry = annotation?.geometry_json
  return Boolean(
    annotation?.type === 'polygon' &&
      geometry?.type === 'polygon' &&
      Array.isArray(geometry.points) &&
      geometry.points.length >= 3,
  )
}

function polygonPointsAttr(points: Point[] | undefined) {
  return (points ?? []).map((point) => `${Math.round(point.x)},${Math.round(point.y)}`).join(' ')
}

function cloneGeometry(geometry: Geometry): Geometry {
  if (geometry.type === 'bbox') {
    return {
      ...geometry,
      keypoints: geometry.keypoints?.map((keypoint) => ({ ...keypoint })),
    }
  }
  if (geometry.type === 'polygon') {
    return {
      ...geometry,
      points: geometry.points?.map((point) => ({ ...point })),
    }
  }
  return { ...geometry }
}

function cloneAnnotations(rows = annotations.value): AnnotationRow[] {
  return rows.map((row) => ({
    id: row.id,
    label_id: row.label_id,
    type: row.type,
    geometry_json: cloneGeometry(row.geometry_json),
  }))
}

function annotationCoordinateText(row: AnnotationRow) {
  if (isBboxAnnotation(row)) {
    return `x ${Math.round(row.geometry_json.x)}, y ${Math.round(row.geometry_json.y)}, ${Math.round(
      row.geometry_json.width,
    )} x ${Math.round(row.geometry_json.height)}`
  }
  if (row.geometry_json.type === 'mask') {
    return row.geometry_json.split ? `Mask 标注 / ${row.geometry_json.split}` : 'Mask 标注'
  }
  if (row.geometry_json.type === 'polygon') {
    return `Polygon ${row.geometry_json.points?.length ?? 0} 点`
  }
  return '未知标注'
}

function pushHistory() {
  undoStack.value.push(cloneAnnotations())
  redoStack.value = []
}

function setTool(nextTool: Tool) {
  if (nextTool !== 'polygon') {
    draftPolygon.value = []
  }
  tool.value = nextTool
}

function labelColor(labelId: number) {
  return labels.value.find((label) => label.id === labelId)?.color || '#00d9ff'
}

function labelName(labelId: number) {
  return labels.value.find((label) => label.id === labelId)?.name || ''
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value))
}

function normalizeVisible(value: unknown) {
  const visible = Number(value)
  if (visible === 1 || visible === 2) return visible
  return 0
}

function normalizeKeypoint(point: Partial<Keypoint> | undefined, index: number): Keypoint {
  return {
    name: point?.name || COCO_KEYPOINT_NAMES[index] || `keypoint_${index + 1}`,
    x: clamp(Math.round(Number(point?.x ?? 0)), 0, imageSize.width),
    y: clamp(Math.round(Number(point?.y ?? 0)), 0, imageSize.height),
    visible: normalizeVisible(point?.visible),
  }
}

function ensurePoseKeypoints(geometry: BboxGeometry): BboxGeometry {
  if (!isPoseDataset.value && !geometry.keypoints?.length) {
    return geometry
  }
  const existing = geometry.keypoints ?? []
  return {
    ...geometry,
    keypoints: COCO_KEYPOINT_NAMES.map((_, index) => normalizeKeypoint(existing[index], index)),
  }
}

function setZoom(value: number) {
  zoom.value = clamp(Number(value.toFixed(2)), 0.25, 4)
}

function zoomIn() {
  setZoom(zoom.value + 0.1)
}

function zoomOut() {
  setZoom(zoom.value - 0.1)
}

function resetZoom() {
  setZoom(1)
}

function onWheelZoom(event: WheelEvent) {
  setZoom(zoom.value + (event.deltaY < 0 ? 0.1 : -0.1))
}

function normalizeRect(start: Point, end: Point): BboxGeometry {
  const x1 = clamp(start.x, 0, imageSize.width)
  const y1 = clamp(start.y, 0, imageSize.height)
  const x2 = clamp(end.x, 0, imageSize.width)
  const y2 = clamp(end.y, 0, imageSize.height)
  return {
    type: 'bbox',
    x: Math.round(Math.min(x1, x2)),
    y: Math.round(Math.min(y1, y2)),
    width: Math.round(Math.abs(x2 - x1)),
    height: Math.round(Math.abs(y2 - y1)),
  }
}

function clampRect(rect: BboxGeometry): BboxGeometry {
  const width = clamp(Math.round(rect.width), MIN_BOX_SIZE, imageSize.width)
  const height = clamp(Math.round(rect.height), MIN_BOX_SIZE, imageSize.height)
  const x = clamp(Math.round(rect.x), 0, Math.max(0, imageSize.width - width))
  const y = clamp(Math.round(rect.y), 0, Math.max(0, imageSize.height - height))
  const geometry = {
    type: 'bbox' as const,
    x,
    y,
    width,
    height,
    keypoints: rect.keypoints?.map((keypoint, index) => normalizeKeypoint(keypoint, index)),
  }
  return ensurePoseKeypoints(geometry)
}

function translateGeometry(geometry: BboxGeometry, dx: number, dy: number): BboxGeometry {
  const moved = clampRect({
    ...geometry,
    x: geometry.x + dx,
    y: geometry.y + dy,
  })
  const appliedDx = moved.x - geometry.x
  const appliedDy = moved.y - geometry.y
  return {
    ...moved,
    keypoints: moved.keypoints?.map((keypoint) => ({
      ...keypoint,
      x: clamp(Math.round(keypoint.x + appliedDx), 0, imageSize.width),
      y: clamp(Math.round(keypoint.y + appliedDy), 0, imageSize.height),
    })),
  }
}

function pointerToImagePoint(event: PointerEvent): Point {
  const svg = svgElement.value
  if (!svg) return { x: 0, y: 0 }
  const rect = svg.getBoundingClientRect()
  return {
    x: clamp(((event.clientX - rect.left) / rect.width) * imageSize.width, 0, imageSize.width),
    y: clamp(((event.clientY - rect.top) / rect.height) * imageSize.height, 0, imageSize.height),
  }
}

function syncFormFromAnnotation(index: number | undefined) {
  selectedAnnotationIndex.value = index
  if (index === undefined) return
  const annotation = annotations.value[index]
  if (!annotation) return
  bboxForm.label_id = annotation.label_id
  if (!isBboxAnnotation(annotation)) return
  bboxForm.x = Math.round(annotation.geometry_json.x)
  bboxForm.y = Math.round(annotation.geometry_json.y)
  bboxForm.width = Math.round(annotation.geometry_json.width)
  bboxForm.height = Math.round(annotation.geometry_json.height)
}

function selectAnnotation(index: number) {
  tool.value = 'select'
  draftPolygon.value = []
  syncFormFromAnnotation(index)
}

function selectAnnotationByRow(row: AnnotationRow) {
  const index = annotations.value.indexOf(row)
  if (index >= 0) {
    selectAnnotation(index)
  }
}

function applyFormToSelected() {
  if (selectedAnnotationIndex.value === undefined) return
  const annotation = annotations.value[selectedAnnotationIndex.value]
  if (!bboxForm.label_id || annotation.type === 'mask') return
  pushHistory()
  annotation.label_id = bboxForm.label_id
  if (!isBboxAnnotation(annotation)) return
  annotation.geometry_json = clampRect({
    ...annotation.geometry_json,
    type: 'bbox',
    x: bboxForm.x,
    y: bboxForm.y,
    width: bboxForm.width,
    height: bboxForm.height,
  })
  syncFormFromAnnotation(selectedAnnotationIndex.value)
}

function addAnnotation(labelId: number, geometry: BboxGeometry) {
  pushHistory()
  annotations.value.push({ label_id: labelId, type: 'bbox', geometry_json: clampRect(geometry) })
  selectAnnotation(annotations.value.length - 1)
  if (isPoseDataset.value) {
    tool.value = 'keypoint'
  }
}

function addBoxFromForm() {
  if (!bboxForm.label_id) return
  addAnnotation(bboxForm.label_id, {
    type: 'bbox',
    x: bboxForm.x,
    y: bboxForm.y,
    width: bboxForm.width,
    height: bboxForm.height,
  })
}

function addPolygonFromPoints(labelId: number, points: Point[]) {
  pushHistory()
  annotations.value.push({
    label_id: labelId,
    type: 'polygon',
    geometry_json: {
      type: 'polygon',
      points: points.map((point) => ({
        x: clamp(Math.round(point.x), 0, imageSize.width),
        y: clamp(Math.round(point.y), 0, imageSize.height),
      })),
    },
  })
  draftPolygon.value = []
  selectAnnotation(annotations.value.length - 1)
}

function finishDraftPolygon() {
  if (!bboxForm.label_id || draftPolygon.value.length < 3) return
  addPolygonFromPoints(bboxForm.label_id, draftPolygon.value)
}

function cancelDraftPolygon() {
  draftPolygon.value = []
}

function distanceBetween(first: Point, second: Point) {
  return Math.hypot(first.x - second.x, first.y - second.y)
}

function addDraftPolygonPoint(point: Point) {
  if (!bboxForm.label_id) return
  const roundedPoint = {
    x: clamp(Math.round(point.x), 0, imageSize.width),
    y: clamp(Math.round(point.y), 0, imageSize.height),
  }
  const firstPoint = draftPolygon.value[0]
  if (firstPoint && draftPolygon.value.length >= 3 && distanceBetween(firstPoint, roundedPoint) <= 10 / zoom.value) {
    finishDraftPolygon()
    return
  }
  draftPolygon.value.push(roundedPoint)
}

function onCanvasPointerDown(event: PointerEvent) {
  if (tool.value === 'keypoint') {
    if (selectedAnnotationIndex.value === undefined) return
    setActiveKeypoint(pointerToImagePoint(event))
    return
  }
  if (tool.value === 'polygon') {
    selectedAnnotationIndex.value = undefined
    addDraftPolygonPoint(pointerToImagePoint(event))
    return
  }
  if (tool.value !== 'bbox' || !bboxForm.label_id) {
    selectedAnnotationIndex.value = undefined
    return
  }
  pointerAction.value = 'drawing'
  actionStart.value = pointerToImagePoint(event)
  draftRect.value = { type: 'bbox', x: actionStart.value.x, y: actionStart.value.y, width: 0, height: 0 }
  svgElement.value?.setPointerCapture(event.pointerId)
}

function onCanvasPointerMove(event: PointerEvent) {
  if (!pointerAction.value || !actionStart.value) return
  const currentPoint = pointerToImagePoint(event)

  if (pointerAction.value === 'drawing') {
    draftRect.value = normalizeRect(actionStart.value, currentPoint)
    return
  }

  const index = selectedAnnotationIndex.value
  if (index === undefined || !actionSnapshot.value) return

  if (pointerAction.value === 'moving') {
    const dx = currentPoint.x - actionStart.value.x
    const dy = currentPoint.y - actionStart.value.y
    annotations.value[index].geometry_json = translateGeometry(actionSnapshot.value.geometry_json, dx, dy)
  }

  if (pointerAction.value === 'resizing' && resizeHandle.value) {
    annotations.value[index].geometry_json = resizeGeometry(
      actionSnapshot.value.geometry_json,
      currentPoint,
      resizeHandle.value,
    )
  }
  if (pointerAction.value === 'moving-keypoint') {
    updateKeypointPosition(index, selectedKeypointIndex.value, currentPoint, false)
  }
  syncFormFromAnnotation(index)
}

function finishPointerAction(event?: PointerEvent) {
  if (event && svgElement.value?.hasPointerCapture(event.pointerId)) {
    svgElement.value.releasePointerCapture(event.pointerId)
  }
  if (pointerAction.value === 'drawing' && draftRect.value && bboxForm.label_id) {
    if (draftRect.value.width >= MIN_BOX_SIZE && draftRect.value.height >= MIN_BOX_SIZE) {
      addAnnotation(bboxForm.label_id, draftRect.value)
    }
  }
  pointerAction.value = null
  actionStart.value = null
  actionSnapshot.value = null
  resizeHandle.value = null
  draftRect.value = null
}

function selectPolygon(index: number, event: PointerEvent) {
  if (tool.value !== 'select') return
  event.stopPropagation()
  selectAnnotation(index)
}

function startMove(index: number, event: PointerEvent) {
  if (tool.value !== 'select') {
    return
  }
  const annotation = annotations.value[index]
  if (!isBboxAnnotation(annotation)) return
  pushHistory()
  selectAnnotation(index)
  pointerAction.value = 'moving'
  actionStart.value = pointerToImagePoint(event)
  actionSnapshot.value = cloneAnnotations([annotation])[0] as BboxAnnotationRow
  svgElement.value?.setPointerCapture(event.pointerId)
}

function startResize(index: number, handle: ResizeHandle, event: PointerEvent) {
  const annotation = annotations.value[index]
  if (!isBboxAnnotation(annotation)) return
  pushHistory()
  selectAnnotation(index)
  pointerAction.value = 'resizing'
  resizeHandle.value = handle
  actionStart.value = pointerToImagePoint(event)
  actionSnapshot.value = cloneAnnotations([annotation])[0] as BboxAnnotationRow
  svgElement.value?.setPointerCapture(event.pointerId)
}

function resizeGeometry(original: BboxGeometry, point: Point, handle: ResizeHandle): BboxGeometry {
  const left = original.x
  const top = original.y
  const right = original.x + original.width
  const bottom = original.y + original.height

  const nextLeft = handle.includes('w') ? point.x : left
  const nextRight = handle.includes('e') ? point.x : right
  const nextTop = handle.includes('n') ? point.y : top
  const nextBottom = handle.includes('s') ? point.y : bottom
  return clampRect(normalizeRect({ x: nextLeft, y: nextTop }, { x: nextRight, y: nextBottom }))
}

function resizeHandles(annotation: BboxAnnotationRow) {
  const { x, y, width, height } = annotation.geometry_json
  return [
    { name: 'nw' as const, x, y },
    { name: 'ne' as const, x: x + width, y },
    { name: 'sw' as const, x, y: y + height },
    { name: 'se' as const, x: x + width, y: y + height },
  ]
}

function visibleKeypoints(annotation: AnnotationRow) {
  if (!isBboxAnnotation(annotation)) return []
  return (annotation.geometry_json.keypoints ?? [])
    .map((keypoint, index) => ({ ...keypoint, index }))
    .filter((keypoint) => keypoint.visible > 0)
}

function keypointSegments(annotation: AnnotationRow) {
  if (!isBboxAnnotation(annotation)) return []
  const keypoints = annotation.geometry_json.keypoints ?? []
  return COCO_SKELETON.flatMap(([from, to]) => {
    const start = keypoints[from]
    const end = keypoints[to]
    if (!start || !end || start.visible <= 0 || end.visible <= 0) return []
    return [
      {
        key: `${from}-${to}`,
        x1: start.x,
        y1: start.y,
        x2: end.x,
        y2: end.y,
      },
    ]
  })
}

function updateKeypointPosition(annotationIndex: number, keypointIndex: number, point: Point, push = true) {
  const annotation = annotations.value[annotationIndex]
  if (!isBboxAnnotation(annotation)) return
  if (push) pushHistory()
  annotation.geometry_json = ensurePoseKeypoints(annotation.geometry_json)
  const keypoint = annotation.geometry_json.keypoints?.[keypointIndex]
  if (!keypoint || !annotation.geometry_json.keypoints) return
  annotation.geometry_json.keypoints[keypointIndex] = {
    ...keypoint,
    x: Math.round(point.x),
    y: Math.round(point.y),
    visible: keypoint.visible === 0 ? 2 : keypoint.visible,
  }
}

function setActiveKeypoint(point: Point) {
  if (selectedAnnotationIndex.value === undefined) return
  updateKeypointPosition(selectedAnnotationIndex.value, selectedKeypointIndex.value, point)
  selectedKeypointIndex.value = Math.min(COCO_KEYPOINT_NAMES.length - 1, selectedKeypointIndex.value + 1)
}

function startKeypointMove(index: number, keypointIndex: number, event: PointerEvent) {
  if (!isPoseDataset.value) return
  const annotation = annotations.value[index]
  if (!isBboxAnnotation(annotation)) return
  pushHistory()
  selectAnnotation(index)
  tool.value = 'keypoint'
  selectedKeypointIndex.value = keypointIndex
  pointerAction.value = 'moving-keypoint'
  actionStart.value = pointerToImagePoint(event)
  actionSnapshot.value = cloneAnnotations([annotation])[0] as BboxAnnotationRow
  svgElement.value?.setPointerCapture(event.pointerId)
}

function selectKeypointRow(row: { index: number }) {
  selectedKeypointIndex.value = row.index
  if (isPoseDataset.value) {
    tool.value = 'keypoint'
  }
}

function keypointRowClass({ row }: { row: { index: number } }) {
  return row.index === selectedKeypointIndex.value ? 'active-keypoint-row' : ''
}

function normalizeAnnotationFromApi(item: AnnotationRow): AnnotationRow {
  if (item.type === 'mask' || item.geometry_json?.type === 'mask') {
    return {
      id: item.id,
      label_id: item.label_id,
      type: 'mask',
      geometry_json: {
        ...item.geometry_json,
        type: 'mask',
      },
    }
  }
  if (item.type === 'polygon' || item.geometry_json?.type === 'polygon') {
    const geometry = item.geometry_json as PolygonGeometry
    return {
      id: item.id,
      label_id: item.label_id,
      type: 'polygon',
      geometry_json: {
        type: 'polygon',
        points: Array.isArray(geometry.points) ? geometry.points.map((point) => ({ ...point })) : [],
      },
    }
  }
  const geometry = item.geometry_json as Partial<BboxGeometry>
  return {
    id: item.id,
    label_id: item.label_id,
    type: 'bbox',
    geometry_json: clampRect({
      type: 'bbox',
      x: Number(geometry.x ?? 0),
      y: Number(geometry.y ?? 0),
      width: Number(geometry.width ?? MIN_BOX_SIZE),
      height: Number(geometry.height ?? MIN_BOX_SIZE),
      keypoints: geometry.keypoints,
    }),
  }
}

function previousKeypoint() {
  selectedKeypointIndex.value = Math.max(0, selectedKeypointIndex.value - 1)
}

function nextKeypoint() {
  selectedKeypointIndex.value = Math.min(COCO_KEYPOINT_NAMES.length - 1, selectedKeypointIndex.value + 1)
}

function markActiveKeypoint(visible: number) {
  const annotation = selectedAnnotation.value
  if (!isBboxAnnotation(annotation)) return
  pushHistory()
  annotation.geometry_json = ensurePoseKeypoints(annotation.geometry_json)
  const keypoint = annotation.geometry_json.keypoints?.[selectedKeypointIndex.value]
  if (!keypoint || !annotation.geometry_json.keypoints) return
  annotation.geometry_json.keypoints[selectedKeypointIndex.value] = {
    ...keypoint,
    visible,
  }
}

function deleteAnnotationAt(index: number) {
  if (annotations.value[index]?.type === 'mask') return
  pushHistory()
  annotations.value.splice(index, 1)
  selectedAnnotationIndex.value = undefined
}

function deleteAnnotation(row: AnnotationRow) {
  const index = annotations.value.indexOf(row)
  if (index < 0) return
  deleteAnnotationAt(index)
}

function deleteSelected() {
  if (selectedAnnotationIndex.value === undefined) return
  deleteAnnotationAt(selectedAnnotationIndex.value)
}

function undo() {
  const previous = undoStack.value.pop()
  if (!previous) return
  redoStack.value.push(cloneAnnotations())
  annotations.value = previous
  selectedAnnotationIndex.value = undefined
}

function redo() {
  const next = redoStack.value.pop()
  if (!next) return
  undoStack.value.push(cloneAnnotations())
  annotations.value = next
  selectedAnnotationIndex.value = undefined
}

async function load() {
  let [summaryRes, labelsRes] = await Promise.all([
    http.get<Record<string, any>>(`/datasets/${datasetId}/summary`),
    http.get<LabelRow[]>(`/datasets/${datasetId}/labels`),
  ])
  summary.value = summaryRes.data
  if (isHiddenDataset(summaryRes.data)) {
    ElMessage.info('该演示数据集已隐藏，不在标注工作台展示。')
    await router.replace('/projects')
    return
  }
  if (isClassificationDataset.value) {
    ElMessage.warning('图像分类只需在数据集管理页选择分类标签')
    await router.replace(`/datasets/${datasetId}`)
    return
  }
  if (!labelsRes.data.length) {
    await Promise.all(
      DEFAULT_LABELS.map((label, index) =>
        http.post(`/datasets/${datasetId}/labels`, { ...label, sort_order: index }).catch(() => undefined),
      ),
    )
    labelsRes = await http.get<LabelRow[]>(`/datasets/${datasetId}/labels`)
  }
  labels.value = labelsRes.data
  if (!bboxForm.label_id && labels.value.length) {
    bboxForm.label_id = labels.value[0].id
  }
  await loadImages(imagePage.value)
}

function clearSelectedImage() {
  selectedImageId.value = undefined
  selectedAnnotationIndex.value = undefined
  undoStack.value = []
  redoStack.value = []
  annotations.value = []
  imageSize.width = 1
  imageSize.height = 1
  if (imageUrl.value) {
    URL.revokeObjectURL(imageUrl.value)
    imageUrl.value = ''
  }
  if (maskUrl.value) {
    URL.revokeObjectURL(maskUrl.value)
    maskUrl.value = ''
  }
}

async function loadImages(page = imagePage.value, selectFirst = false) {
  imageLoading.value = true
  try {
    const { data } = await http.get<PaginatedImagesResponse>(`/datasets/${datasetId}/images`, {
      params: { page, page_size: imagePageSize.value },
    })
    images.value = data.items
    imageTotal.value = data.total
    imagePage.value = data.page
    imagePageSize.value = data.page_size

    const selectedStillVisible = images.value.some((image) => image.id === selectedImageId.value)
    if ((selectFirst || !selectedStillVisible) && images.value.length) {
      await selectImage(images.value[0].id)
    } else if (!images.value.length) {
      clearSelectedImage()
    }
  } finally {
    imageLoading.value = false
  }
}

function handleImagePageChange(page: number) {
  void loadImages(page, true)
}

function handleImagePageSizeChange() {
  imagePage.value = 1
  void loadImages(1, true)
}

async function selectImage(imageId: number) {
  selectedImageId.value = imageId
  selectedAnnotationIndex.value = undefined
  undoStack.value = []
  redoStack.value = []
  resetZoom()
  const selectedImage = images.value.find((image) => image.id === imageId)
  if (selectedImage) {
    imageSize.width = selectedImage.width || 1
    imageSize.height = selectedImage.height || 1
  }

  const [annotationRes, imageRes] = await Promise.all([
    http.get<AnnotationRow[]>(`/images/${imageId}/annotations`),
    http.get(`/images/${imageId}/file`, { responseType: 'blob' }),
  ])
  if (imageUrl.value) {
    URL.revokeObjectURL(imageUrl.value)
  }
  if (maskUrl.value) {
    URL.revokeObjectURL(maskUrl.value)
    maskUrl.value = ''
  }
  imageUrl.value = URL.createObjectURL(imageRes.data)
  annotations.value = annotationRes.data.map(normalizeAnnotationFromApi)
  if (
    isSegmentationDataset.value &&
    annotations.value.some((annotation) => ['mask', 'polygon', 'bbox'].includes(annotation.type))
  ) {
    try {
      const { data } = await http.get(`/images/${imageId}/mask`, { responseType: 'blob' })
      maskUrl.value = URL.createObjectURL(data)
    } catch {
      maskUrl.value = ''
    }
  }
  await nextTick()
  updateDisplaySize()
}

function updateDisplaySize() {
  const image = imageElement.value
  if (!image) return
  imageSize.width = image.naturalWidth || imageSize.width
  imageSize.height = image.naturalHeight || imageSize.height
}

function onImageLoaded() {
  updateDisplaySize()
}

async function saveAnnotations() {
  if (!selectedImageId.value) return
  await http.put(`/images/${selectedImageId.value}/annotations`, annotations.value)
  await selectImage(selectedImageId.value)
}

function handleKeydown(event: KeyboardEvent) {
  if (event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement) return
  if (event.key.toLowerCase() === 'v') setTool('select')
  if (event.key.toLowerCase() === 'r') setTool('bbox')
  if (event.key.toLowerCase() === 'p') setTool('polygon')
  if (event.key.toLowerCase() === 'k' && isPoseDataset.value) setTool('keypoint')
  if (event.key === 'Enter' && tool.value === 'polygon') {
    event.preventDefault()
    finishDraftPolygon()
  }
  if (event.key === 'Escape' && tool.value === 'polygon') {
    event.preventDefault()
    cancelDraftPolygon()
  }
  if (event.key === 'Delete') deleteSelected()
  if (event.ctrlKey && event.key.toLowerCase() === 'z') {
    event.preventDefault()
    undo()
  }
  if (event.ctrlKey && event.key.toLowerCase() === 'y') {
    event.preventDefault()
    redo()
  }
}

onMounted(() => {
  load()
  window.addEventListener('resize', updateDisplaySize)
  window.addEventListener('keydown', handleKeydown)
})

onBeforeUnmount(() => {
  if (imageUrl.value) {
    URL.revokeObjectURL(imageUrl.value)
  }
  if (maskUrl.value) {
    URL.revokeObjectURL(maskUrl.value)
  }
  window.removeEventListener('resize', updateDisplaySize)
  window.removeEventListener('keydown', handleKeydown)
})
</script>
