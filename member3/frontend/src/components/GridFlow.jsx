import React, { useMemo } from 'react'
import { ReactFlow, Background, Controls, Handle, Position } from '@xyflow/react'
import '@xyflow/react/dist/style.css'

// Fixed layout approximating the standard IEEE 14-bus single-line diagram.
const POSITIONS = {
  1: { x: 40, y: 140 },
  2: { x: 260, y: 30 },
  3: { x: 600, y: 30 },
  4: { x: 480, y: 150 },
  5: { x: 250, y: 170 },
  6: { x: 250, y: 310 },
  7: { x: 700, y: 120 },
  8: { x: 880, y: 120 },
  9: { x: 700, y: 230 },
  10: { x: 700, y: 330 },
  11: { x: 480, y: 330 },
  12: { x: 250, y: 450 },
  13: { x: 480, y: 450 },
  14: { x: 700, y: 450 },
}

const STATUS = {
  normal: { border: 'border-emerald-500/60', dot: 'bg-emerald-400', label: 'OK' },
  suspicious: { border: 'border-red-500', dot: 'bg-red-400', label: 'SUSPICIOUS' },
  isolated: { border: 'border-amber-400', dot: 'bg-amber-300', label: 'ISOLATED' },
}

function BusNode({ data }) {
  const s = STATUS[data.status]
  return (
    <div className={`w-32 rounded-lg border-2 bg-slate-900 px-2 py-1.5 text-xs shadow ${s.border}`}>
      <Handle type="target" position={Position.Left} style={{ opacity: 0 }} />
      <Handle type="source" position={Position.Right} style={{ opacity: 0 }} />
      <div className="flex items-center justify-between">
        <span className="font-semibold text-slate-100">Bus {data.busId}</span>
        <span className={`h-2 w-2 rounded-full ${s.dot}`} />
      </div>
      <div className="mt-1 text-slate-300">
        {data.voltage === null ? '-' : `${data.voltage.toFixed(3)} pu`}
      </div>
      <div className="flex justify-between text-[10px] text-slate-500">
        <span>z {data.z === null ? '-' : data.z.toFixed(1)}</span>
        <span>{data.cryptoOk === false ? 'hash FAIL' : 'hash ok'}</span>
      </div>
      <div className="mt-0.5 text-[10px] font-medium text-slate-400">{s.label}</div>
    </div>
  )
}

const nodeTypes = { bus: BusNode }

export default function GridFlow({ grid, buses }) {
  const byId = useMemo(() => {
    const map = {}
    for (const b of buses ?? []) map[b.bus_id] = b
    return map
  }, [buses])

  const nodes = useMemo(
    () =>
      (grid?.buses ?? []).map((b) => {
        const live = byId[b.bus_id]
        let status = 'normal'
        if (live?.isolated) status = 'isolated'
        if (live?.suspicious) status = 'suspicious'
        return {
          id: String(b.bus_id),
          type: 'bus',
          position: POSITIONS[b.bus_id] ?? { x: 0, y: 0 },
          draggable: false,
          data: {
            busId: b.bus_id,
            voltage: live ? live.received_voltage : null,
            z: live ? live.z_score : null,
            cryptoOk: live ? live.crypto_ok : null,
            status,
          },
        }
      }),
    [grid, byId],
  )

  const edges = useMemo(
    () =>
      (grid?.branches ?? []).map((br) => {
        const bad = byId[br.from]?.suspicious || byId[br.to]?.suspicious
        return {
          id: `e${br.from}-${br.to}`,
          source: String(br.from),
          target: String(br.to),
          animated: Boolean(bad),
          style: { stroke: bad ? '#f87171' : '#475569', strokeWidth: bad ? 2 : 1.5 },
        }
      }),
    [grid, byId],
  )

  return (
    <div className="h-[540px] w-full overflow-hidden rounded-lg bg-slate-950">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        fitView
        nodesConnectable={false}
        proOptions={{ hideAttribution: false }}
        colorMode="dark"
      >
        <Background color="#1e293b" gap={24} />
        <Controls showInteractive={false} />
      </ReactFlow>
    </div>
  )
}
