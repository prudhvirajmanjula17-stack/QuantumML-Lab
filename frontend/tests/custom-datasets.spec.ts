import {test,expect} from "@playwright/test";
import path from "node:path";
const api="http://127.0.0.1:8000";
const fixture=path.resolve(__dirname,"../../tests/fixtures/custom_demo.csv");
const screenshots=process.env.QUANTUMML_SCREENSHOT_DIR || path.resolve(__dirname,"../test-results/custom-screenshots");

test("invalid CSV displays a useful error",async({page})=>{
  await page.goto("/datasets");
  await page.getByLabel("Upload CSV").setInputFiles({name:"bad.csv",mimeType:"text/csv",buffer:Buffer.from("a,a\n1,2\n")});
  await expect(page.getByRole("alert").filter({hasText:"unique"})).toContainText("unique");
});

test("local CSV comparison matches the downloaded scientific results",async({page,request})=>{
  const errors:string[]=[];
  page.on("pageerror",e=>errors.push(e.message));
  await page.goto("/datasets");
  await page.getByLabel("Upload CSV").setInputFiles(fixture);
  await expect(page.getByText(/Dimensions: 40 rows/)).toBeVisible();
  await page.getByLabel("Target column").selectOption("class");
  await page.getByRole("button",{name:"Validate split"}).click();
  await expect(page.getByText("Split validated")).toBeVisible();
  for(const name of ["RBF SVM","Fidelity QSVC","VQC","Projected SVM"])
    await page.getByLabel(name,{exact:true}).check();
  await page.getByLabel("I understand the local quantum workload").check();
  const submitted=page.waitForResponse(r=>r.url()===api+"/custom/experiments"&&r.request().method()==="POST");
  await page.getByRole("button",{name:"Run selected models"}).click();
  const response=await submitted;
  expect(response.status()).toBe(202);
  const id=(await response.json()).id;
  await expect.poll(async()=> (await (await request.get(api+"/experiments/"+id)).json()).status,
    {timeout:110000}).toBe("completed");
  await expect(page.getByRole("link",{name:"Download results and configuration"})).toBeVisible({timeout:30000});
  const result=await (await request.get(api+"/experiments/"+id+"/download")).json();
  expect(result.rows.map((r:{model:string})=>r.model)).toEqual(["linear","rbf","qsvc","vqc","pqk"]);
  for(const row of result.rows) {
    await expect(page.getByText((100*row.metrics.accuracy).toFixed(1)+"%",{exact:true}).first()).toBeVisible();
    const correct=row.predictions.filter((p:number,i:number)=>p===result.labels[i]).length;
    expect(row.metrics.accuracy).toBeCloseTo(correct/result.labels.length);
  }
  await page.getByLabel("Visualize model").selectOption("qsvc");
  await expect(page.getByRole("img",{name:"Training kernel heatmap"}).locator(".js-plotly-plot")).toBeVisible({timeout:30000});
  await page.screenshot({path:path.join(screenshots,"custom-comparison.png"),fullPage:true});
  await page.getByRole("heading",{name:"4. Experiment results"}).scrollIntoViewIfNeeded();
  await page.screenshot({path:path.join(screenshots,"experiment-results.png")});
  await page.evaluate(()=>window.scrollTo(0,0));
  await page.screenshot({path:path.join(screenshots,"dataset-workspace.png")});
  expect(errors).toEqual([]);
});
