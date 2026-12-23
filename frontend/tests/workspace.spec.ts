import {test,expect} from "@playwright/test";
import path from "node:path";
const api="http://127.0.0.1:8000";
const screenshots=process.env.QUANTUMML_SCREENSHOT_DIR || path.resolve(__dirname,"../test-results/phase8-screenshots");
const pages=[
 ["/","Research overview"],["/laboratory","Experiment lab"],["/comparison","Model comparison"],
 ["/circuits","Circuit explorer"],["/kernels","Kernel explorer"],["/optimization","Optimization laboratory"],
 ["/noise","Noise laboratory"],["/boundaries","Decision boundaries"],["/reports","Reports & guides"]
];
test("all research pages render and capture actual workspace",async({page})=>{
 const errors:string[]=[];
 page.on("pageerror",e=>errors.push(e.message));
  page.on("console",m=>{if(m.type()==="error")errors.push(m.text())});
 page.on("response",r=>{if(r.url().startsWith(api)&&r.status()>=400)errors.push(r.status()+" "+r.url())});
 await page.goto("/");
 for(const [route,title] of pages){
  if(route!=="/")await page.getByRole("navigation").locator('a[href="' + route + '"]').click();
  await expect(page.getByRole("heading",{name:title,exact:true,level:1})).toBeVisible();
  await expect(page.getByText("Loading research data")).toHaveCount(0,{timeout:60000});
  if(route!=="/laboratory"&&route!=="/circuits"&&route!=="/reports"){
    await expect(page.locator(".js-plotly-plot").first()).toBeVisible({timeout:60000});
  }
  if(route==="/circuits")await expect(page.getByAltText("Qiskit circuit diagram")).toBeVisible({timeout:60000});
  await page.screenshot({path:path.join(screenshots,(route.slice(1)||"overview")+".png"),fullPage:true});
 }
 expect(errors).toEqual([]);
});

test("mobile navigation and full-noise confirmation",async({page})=>{
 await page.setViewportSize({width:390,height:844});
 await page.goto("/");
 await page.getByRole("button",{name:"Open navigation"}).click();
 await page.getByRole("link",{name:"Experiment lab",exact:true}).click();
 await page.getByLabel("Model",{exact:true}).selectOption("qsvc");
 await page.getByLabel("Finite-shot simulation").check();
 await page.getByLabel("Workload").selectOption("full");
 await expect(page.getByRole("button",{name:"Run experiment"})).toBeDisabled();
 await page.getByRole("button",{name:"Estimate workload"}).click();
 await expect(page.getByText(/circuit instances/)).toBeVisible();
 await page.getByLabel("I confirm the full simulation workload").check();
 await expect(page.getByRole("button",{name:"Run experiment"})).toBeEnabled();
 const width=await page.evaluate(()=>({scroll:document.documentElement.scrollWidth,view:innerWidth}));
 expect(width.scroll).toBeLessThanOrEqual(width.view);
});
test("selectors and custom controls follow the selected model",async({page})=>{
 await page.goto("/laboratory");
 await page.getByLabel("Dataset",{exact:true}).selectOption("wine");
 await page.getByLabel("Model",{exact:true}).selectOption("vqc");
 await page.getByLabel("Configuration",{exact:true}).selectOption("custom");
 await expect(page.getByLabel("Optimization budget")).toBeVisible();
 await expect(page.getByLabel("SVM regularization")).toHaveCount(0);
 await page.getByLabel("Model",{exact:true}).selectOption("rbf");
 await expect(page.getByLabel("Kernel gamma multiplier")).toBeVisible();
 await expect(page.getByLabel("Optimization budget")).toHaveCount(0);
});
test("classical and quantum experiments match downloaded API results",async({page,request})=>{
 await page.goto("/laboratory");
 for(const model of ["linear","rbf","qsvc","vqc","pqk"]){
  await page.getByLabel("Model",{exact:true}).selectOption(model);
  const submit=page.waitForResponse(r=>r.url()===api+"/experiments"&&r.request().method()==="POST");
  await page.getByRole("button",{name:"Run experiment"}).click();
  const response=await submit;expect(response.status()).toBe(202);
  const id=(await response.json()).id;
  await expect.poll(async()=> (await (await request.get(api+"/experiments/"+id)).json()).status,{timeout:90000}).toBe("completed");
  await expect(page.getByRole("link",{name:"Download result"})).toHaveAttribute("href",api+"/experiments/"+id+"/download",{timeout:90000});
  const job=await (await request.get(api+"/experiments/"+id)).json();
  expect(job.status).toBe("completed");
  const download=await (await request.get(api+"/experiments/"+id+"/download")).json();
  expect(download.metrics.accuracy).toBe(job.result.metrics.accuracy);
  await expect(page.getByText((100*download.metrics.accuracy).toFixed(1)+"%",{exact:true}).first()).toBeVisible();
 }
});
test("error state and retry recover",async({page})=>{
 let fail=true;
 await page.route(api+"/overview",async route=>{
  if(fail){fail=false;await route.fulfill({status:503,body:"Unavailable"});}
  else await route.continue();
 });
 await page.goto("/");
 await expect(page.getByRole("button",{name:"Retry"})).toBeVisible();
 await page.getByRole("button",{name:"Retry"}).click();
 await expect(page.getByText("Supported datasets")).toBeVisible();
});
test("report downloads and circuit controls",async({page,request})=>{
 await page.goto("/reports");
 const link=page.getByRole("link",{name:/OPTIMIZATION_REPORT.md/});
 await expect(link).toBeVisible();
 expect((await request.get(await link.getAttribute("href")||"")).status()).toBe(200);
 await page.goto("/circuits");
 await page.getByLabel("Circuit",{exact:true}).selectOption("vqc");
 await expect(page.getByAltText("Qiskit circuit diagram")).toBeVisible();
 await page.getByRole("button",{name:"Zoom"}).click();
 await expect(page.getByRole("button",{name:"Fit"})).toBeVisible();
});
test("research filters render saved alternative views",async({page})=>{
 const errors:string[]=[];
 page.on("pageerror",e=>errors.push(e.message));
 await page.goto("/kernels");
 await page.getByLabel("Kernel",{exact:true}).selectOption("normalized");
 await page.getByLabel("Seed",{exact:true}).selectOption("7");
 await expect(page.getByText("Phase 7 saved finite-shot training kernel")).toBeVisible();
 await expect(page.locator(".js-plotly-plot").first()).toBeVisible();
 await page.goto("/optimization");
 await page.getByLabel("Model",{exact:true}).selectOption("vqc");
 await expect(page.getByRole("heading",{name:"VQC convergence"})).toBeVisible();
 await page.goto("/boundaries");
 await page.getByLabel("Dataset",{exact:true}).selectOption("wine");
 await expect(page.getByText(/First two scaled PCA components/)).toBeVisible();
 expect(errors).toEqual([]);
});

test("loading and disconnected backend recover",async({page})=>{
 let release:()=>void=()=>{};
 const pending=new Promise<void>(resolve=>{release=resolve});
 await page.route(api+"/health",route=>route.abort("failed"));
 await page.route(api+"/overview",async route=>{await pending;await route.abort("failed")});
 await page.goto("/");
 await expect(page.getByText("Loading research data")).toBeVisible();
 await expect(page.getByText("API offline")).toBeVisible();
 release();
 await expect(page.getByRole("button",{name:"Retry"})).toBeVisible();
 await page.unroute(api+"/overview");
 await page.unroute(api+"/health");
 await page.getByRole("button",{name:"Retry"}).click();
 await expect(page.getByText("Supported datasets")).toBeVisible();
 await page.reload();
 await expect(page.getByText("API connected")).toBeVisible();
});

test("empty local history and dataset workspace remain usable",async({page})=>{
 await page.route(api+"/experiments",route=>route.fulfill({json:[]}));
 await page.route(api+"/custom/datasets",route=>route.fulfill({json:[]}));
 await page.goto("/laboratory");
 await expect(page.getByText("No saved local runs.")).toBeVisible();
 await page.goto("/datasets");
 await expect(page.getByLabel("Upload CSV")).toBeEnabled();
 await expect(page.getByLabel("Local dataset")).toHaveValue("");
});
