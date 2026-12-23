"use client";
export {OverviewPage} from "./overview";
import {CustomDatasetsPage} from "./custom-datasets";
import {LabPage} from "./lab";
import {ComparisonPage,CircuitPage,KernelPage,OptimizationPage,NoisePage,BoundaryPage,ReportsPage} from "./explorers";
export function SectionPage({section}:{section:string}) {
 switch(section){
  case "datasets":return <CustomDatasetsPage/>;
  case "laboratory":return <LabPage/>;
  case "comparison":return <ComparisonPage/>;
  case "circuits":return <CircuitPage/>;
  case "kernels":return <KernelPage/>;
  case "optimization":return <OptimizationPage/>;
  case "noise":return <NoisePage/>;
  case "boundaries":return <BoundaryPage/>;
  case "reports":return <ReportsPage/>;
  default:return null;
 }
}
