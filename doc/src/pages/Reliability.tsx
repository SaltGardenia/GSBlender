import { Code } from '../components/Code'
import { H2, H3, Note, Table } from '../components/doc'
import { to } from '../lib/router'
import { useI18n } from '../i18n'

/**
 * What the end-to-end rounds found and how the toolkit answers it: each card is
 * a behaviour a test pins, not a feature list. The numbers are the ones the
 * regression tests assert, and `found` is the round that found the defect.
 */
const CONTRACTS = [
  {
    id: 'region-size',
    found: 'round 6',
    title: 'One region, one size',
    tools: 'get_region_info · get_region_statistics · list_regions · select_by_region_id',
    body: 'A region readout counts the rows that are alive. Deleting three gaussians out of a 3000-row region makes it 2997 everywhere — the info, the statistics, the list and the selection — while the stored mask keeps all 3000 rows, because a deletion does not change what the region is.',
    code: `sdk.get_region_info("top")["count"]             # 2997
sdk.get_region_statistics("top")["count"]       # 2997
sdk.select_by_region_id("top")["selected"]       # 2997
sdk.undo_action()                                # the three rows are back`,
  },
  {
    id: 'row-layout',
    found: 'round 5',
    title: 'Every row layout reads',
    tools: 'duplicate_gaussians · delete_gaussians · compact · RegionSet.mask',
    body: 'Rows are renumbered by a compaction, appended by a duplication and cropped by a save. A region mask written for an older layout is laid over the object’s current rows before it is indexed — on every read, never written back — so no reader raises IndexError after a structural edit and no read changes what the region is.',
    code: `sdk.create_region("top", indices=range(20000))
token = sdk.request_action_approval("delete_gaussians", approve=True)["token"]
sdk.execute_action("delete_gaussians", {"indices": [10, 11]}, approval=token)
sdk.session.get().compact()                      # rows renumbered
sdk.get_region_boundary("top")                   # still answers`,
  },
  {
    id: 'lineage',
    found: 'round 9',
    title: 'A region keeps its history',
    tools: 'track_region_lineage · snapshot_region · split_region · rename_region',
    body: 'After a split or a rename the old name is gone but the gaussians are not. Lineage matches the snapshot by stable id and reports where they went instead of calling them dead.',
    code: `sdk.track_region_lineage("top", snapshot=True)
sdk.split_region("top", "position", k=2)
sdk.track_region_lineage("top")
# died 0 · successors [top.1 10000, top.2 10000]`,
  },
  {
    id: 'io',
    found: 'round 6',
    title: 'What you save is what you load',
    tools: 'save_asset · import_gaussian_asset · export_region_annotations',
    body: 'A tombstoned row stays deleted through a PLY round trip, and region annotations say what kind of file they were given: a missing file, a file that is not JSON and a JSON without regions each get their own error code.',
    code: `sdk.save_asset(path="kettle.ply")               # writes the deleted column too
sdk.import_gaussian_asset("kettle.ply")         # the same rows are deleted
sdk.export_region_annotations("topo.json")      # regions keyed by rows
sdk.import_region_annotations("out.bin")        # bad_format, not a count mismatch`,
  },
  {
    id: 'focus',
    found: 'round 10',
    title: 'Focusing an object makes it the one you edit',
    tools: 'focus_object · list_objects · get_object_info',
    body: 'With two assets open, focusing one and then editing without naming an object edited whichever asset was loaded first. Focusing now makes its object the active one, the result names it, and list_objects says which one that is.',
    code: `sdk.load_asset(kettle, name="kettle")
sdk.load_asset(duck, name="duck")
sdk.focus_object("kettle")["object"]             # "kettle"
sdk.set_roughness(0.3)["updated"]                # kettle's rows
[o for o in sdk.list_objects() if o["active"]]   # kettle`,
  },
  {
    id: 'resolution',
    found: 'round 10',
    title: 'A resolution is a size, however it is written',
    tools: 'generate_orbit_views · generate_spherical_views · generate_local_views · render_region_closeup',
    body: 'One number means a square, (w, h) is kept, and a string from a JSON client is parsed: "256", "256x256", "256,256". The camera generators and the region close-up read it the same way, so a plan that asks for 256 gets 256.',
    code: `sdk.generate_orbit_views(num_views=8, resolution=256)   # 256 x 256 cameras
sdk.render_region_closeup("top", resolution="256x256")
sdk.set_camera_pose(position, target, resolution=(512, 512))`,
  },
  {
    id: 'history',
    found: 'round 10',
    title: 'A checkpoint restore is a step you can undo',
    tools: 'create_checkpoint · restore_checkpoint · undo_action · restore_previous',
    body: 'Undoing right after restoring a checkpoint used to replay a step the checkpoint had already written over — nothing changed. The restore is now the last step: an undo puts back the state it replaced, and later edits undo back to the checkpoint first.',
    code: `sdk.create_checkpoint("cp1")
sdk.set_roughness(0.9)
sdk.restore_checkpoint("cp1")                    # steps_undone 3
sdk.undo_action()                                # restored: before, checkpoint cp1
sdk.undo_action()                                # empty_history: written over`,
  },
  {
    id: 'baseline',
    found: 'round 10',
    title: 'A region can be put back to what it was',
    tools: 'restore_material_region · estimate_roughness · estimate_albedo · estimate_metallic',
    body: 'The undo point of a region edit is the value the region had before it. The estimators write regions too and now record that value like the editing tools, so "estimate, dislike it, put it back" works for an estimated region as well.',
    code: `sdk.create_region("top", indices=range(0, 500))
sdk.estimate_roughness(region_id="top")
sdk.restore_material_region("top")["restored_fields"]   # ['roughness']`,
  },
  {
    id: 'uncertainty',
    found: 'round 10',
    title: 'An answer names the tool that changes it',
    tools: 'get_material_uncertainty · estimate_material_confidence · estimate_sh_base_colour',
    body: 'No confidence yet is an answer, not an error — and it names the two tools that record one. The estimate_* tools do not, so a plan that followed the old hint ran estimate_roughness and got the same answer again.',
    code: `sdk.get_material_uncertainty()["available"]       # False
sdk.get_material_uncertainty()["writers"]
# ['estimate_material_confidence', 'estimate_sh_base_colour']`,
  },
  {
    id: 'catalogue',
    found: 'round 10',
    title: 'The catalogue and the SDK are the same list',
    tools: 'tool_catalogue · execute_action · reset_operation_budget',
    body: 'execute_action, the HTTP API and MCP resolve a tool by name through the catalogue. A method that existed but had no catalogue entry could not be called through any of them; a test now keeps the two lists equal in both directions.',
    code: `sdk.execute_action("reset_operation_budget", {"budget": 3})
len(sdk.tool_catalogue()["tools"])               # 284, same as the SDK`,
  },
  {
    id: 'control',
    found: 'round 4',
    title: 'The budget and the pause stop edits',
    tools: 'set_operation_budget · pause_task · stop_task · reset_operation_budget',
    body: 'A budget of N allows exactly N edits; the N+1-th is refused with code budget. A paused run refuses edits but still answers reads. reset_operation_budget gives a stopped run a new budget and puts it back to running.',
    code: `sdk.set_operation_budget(2)
sdk.set_roughness(0.2, region_id="all")         # counted
sdk.set_roughness(0.3, region_id="all")         # counted
sdk.set_roughness(0.4, region_id="all")         # OutOfBudget (code budget)
sdk.reset_operation_budget(5)                   # running again`,
  },
  {
    id: 'errors',
    found: 'round 4',
    title: 'Errors say what to do',
    tools: 'get_object_info · load_asset · focus_object',
    body: 'The first call of a fresh session names the way out, a missing active object names the objects that exist, and a misspelt name lists the ones that do.',
    code: `sdk.get_object_info()
# no gaussian object in the session; load one with load_asset(path) ...
sdk.get_object_info("probr")
# gaussian object 'probr' not found; the session holds ['probe']`,
  },
] as const

export function Reliability() {
  const { t } = useI18n()

  return (
    <>
      <header className="page-head">
        <span className="eyebrow">{t('Reliability')}</span>
        <h1 className="display">{t('Every round of end-to-end testing leaves a contract behind.')}</h1>
        <p className="lede">
          {t(
            'The suite is run against real reconstructions, not just fixtures. What it broke is listed here with the behaviour that now holds — each entry is pinned by a regression test, so the answer cannot quietly drift.',
          )}
        </p>
      </header>

      <H2 id="contracts">{t('The contracts')}</H2>
      {CONTRACTS.map((c) => (
        <div key={c.id} className="contract" id={c.id}>
          <H3 id={`${c.id}-h`}>{t(c.title)}</H3>
          <p className="muted tools-line">
            {t(c.found)} · {c.tools}
          </p>
          <p>{t(c.body)}</p>
          <Code code={c.code} />
        </div>
      ))}

      <H2 id="http">{t('The HTTP API is part of the contract')}</H2>
      <p>
        {t(
          'A remote agent gets the same envelope whether the call worked or not, and the status code says which kind of failure it hit:',
        )}
      </p>
      <Table
        head={[t('Status'), t('When'), t('Body carries')]}
        rows={[
          [<code className="inline">200</code>, t('the tool ran'),
           <code className="inline">{t('result, action_id and state_version')}</code>],
          [<code className="inline">400</code>, t('bad argument, wrong keyword, wrong type'),
           <code className="inline">error_code · required_arguments · example</code>],
          [<code className="inline">403</code>, t('destructive tool without an approval'),
           <code className="inline">error_code · hint</code>],
          [<code className="inline">404</code>, t('unknown object, region, checkpoint or tool name'),
           <code className="inline">error_code · plan_id</code>],
          [<code className="inline">409</code>, t('paused, budget spent, nothing to undo or redo'),
           <code className="inline">error_code · state_version</code>],
        ]}
      />
      <Code
        lang="bash"
        code={`GET  /tools                                   # every tool: id, signature, required arguments, example
GET  /tools/set_roughness                 # one tool, with its example body
POST /tools/set_roughness -d '{"roughness": 0.3}'
POST /tools/delete_gaussians/dry_run -d '{"indices": [0, 1]}'   # classify + impact, run nothing`}
      />
      <Note kind="note" title={t('Conventions first.')}>
        {t(
          'Quaternion order, image row order and camera basis are the three things that go wrong silently; they are published once in sdk.conventions() and every tool follows the same table.',
        )}
      </Note>

      <p>
        {t('The same tools, grouped by layer, are in the')}{' '}
        <a className="link" {...to('/tools')}>
          {t('tool reference')}
        </a>
        {t(', and the reasoning layers are described in')}{' '}
        <a className="link" {...to('/phase-2')}>
          {t('Reasoning')}
        </a>
        {t('.')}
      </p>
    </>
  )
}
