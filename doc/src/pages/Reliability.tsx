import { Code } from '../components/Code'
import { H2, H3, Note, Table } from '../components/doc'
import { to } from '../lib/router'
import { useI18n } from '../i18n'

/**
 * What the end-to-end rounds found and how the toolkit answers it: each card is
 * a behaviour a test pins, not a feature list. The numbers are the ones the
 * regression tests assert.
 */
const CONTRACTS = [
  {
    id: 'region-size',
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
    title: 'Every row layout reads',
    tools: 'duplicate_gaussians · delete_gaussians · compact · RegionSet.mask',
    body: 'Rows are renumbered by a compaction, appended by a duplication and cropped by a save. A region mask written for an older layout is laid over the object’s current rows before it is indexed, so no reader raises IndexError after a structural edit.',
    code: `sdk.create_region("top", indices=range(20000))
token = sdk.request_action_approval("delete_gaussians", approve=True)["token"]
sdk.execute_action("delete_gaussians", {"indices": [10, 11]}, approval=token)
sdk.session.get().compact()                      # rows renumbered
sdk.get_region_boundary("top")                   # still answers`,
  },
  {
    id: 'lineage',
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
    title: 'What you save is what you load',
    tools: 'save_asset · import_gaussian_asset · export_region_annotations',
    body: 'A tombstoned row stays deleted through a PLY round trip, and region annotations say what kind of file they were given: a missing file, a file that is not JSON and a JSON without regions each get their own error code.',
    code: `sdk.save_asset(path="kettle.ply")               # writes the deleted column too
sdk.import_gaussian_asset("kettle.ply")         # the same rows are deleted
sdk.export_region_annotations("topo.json")      # regions keyed by rows
sdk.import_region_annotations("out.bin")        # bad_format, not a count mismatch`,
  },
  {
    id: 'control',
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
          <p className="muted tools-line">{c.tools}</p>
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
          [<code className="inline">200</code>, t('the tool ran'), t('result, action_id and state_version')],
          [<code className="inline">400</code>, t('bad argument, wrong keyword, wrong type'),
           <code className="inline">error_code</code>],
          [<code className="inline">403</code>, t('destructive tool without an approval'),
           <code className="inline">hint</code>],
          [<code className="inline">404</code>, t('unknown object, region, checkpoint or tool name'), 'plan_id'],
          [<code className="inline">409</code>, t('paused, budget spent, nothing to undo or redo'), 'state_version'],
        ]}
      />
      <Code
        lang="bash"
        code={`GET  /tools/set_roughness                 # signature, required arguments, example body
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
